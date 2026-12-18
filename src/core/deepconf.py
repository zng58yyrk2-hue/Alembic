"""Online DeepConf streaming client, loop watchdog, KV-cached forced-</think> recovery,
and concurrent --parallel N trajectory runner for llama-server."""
from __future__ import annotations

import base64
import binascii
import concurrent.futures
import http.client
import io
import json
import math
import queue
import re
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union
from urllib.parse import urlsplit


ChatContent = Union[str, List[Dict[str, Any]]]
_IMAGE_DATA_URI = re.compile(r"data:image/(?:png|jpeg|webp|gif);base64,", re.I)
_MAX_IMAGE_BYTES = 8 * 1024 * 1024
_DEFAULT_UNSCOPED_TIMEOUT_S = 3600.0
_THINK_START = "<think>"
_THINK_END = "</think>"


def template_kwargs(reasoning_effort: str) -> Dict[str, Any]:
    """Chat-template switches for one effort level.

    The Qwen4 template rejects reasoning_effort=off while enable_thinking is true, and llama-server's chat
    endpoint enables thinking by default, so "off" must also say enable_thinking=false. Other levels are sent
    exactly as before.
    """
    if reasoning_effort == "off":
        return {"reasoning_effort": "off", "enable_thinking": False}
    return {"reasoning_effort": reasoning_effort}


def split_chat_content(content: ChatContent) -> tuple:
    """Return routing text and validated, inline image parts in OpenAI chat format."""
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list) or not content:
        raise ValueError("chat content must be text or a nonempty list of text/image_url parts")
    text, images = [], []
    for part in content:
        if not isinstance(part, dict):
            raise ValueError("invalid chat content part")
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            text.append(part["text"])
            continue
        image = part.get("image_url")
        url = image.get("url") if isinstance(image, dict) else None
        header = _IMAGE_DATA_URI.match(url) if isinstance(url, str) else None
        if part.get("type") != "image_url" or header is None:
            raise ValueError("images must be inline PNG, JPEG, WebP or GIF base64 data URLs")
        if len(url) - header.end() > 4 * ((_MAX_IMAGE_BYTES + 2) // 3):
            raise ValueError("image exceeds the 8 MiB limit")
        try:
            size = len(base64.b64decode(url[header.end():], validate=True))
        except (ValueError, binascii.Error):
            raise ValueError("invalid base64 image data") from None
        if not 1 <= size <= _MAX_IMAGE_BYTES:
            raise ValueError("image must contain 1 byte to 8 MiB of data")
        images.append(part)
    return "\n".join(text), images


@dataclass
class TrajectoryResult:
    branch_id: str
    content: str
    reasoning: str
    wall_s: float
    ttft_s: float
    prompt_tokens: int
    reasoning_tokens: int
    content_tokens: int
    total_gen_tokens: int
    finish_reason: str
    # DeepConf signals (higher = MORE confident; smaller min_group_conf = worse uncertainty trough)
    mean_conf: float
    min_group_conf_64: float
    tail_conf_10pct: float
    mean_chosen_lp: float
    cached_tokens: int = 0
    cont_cached_tokens: int = 0
    pruned_early: bool = False
    prune_reason: Optional[str] = None
    forced_think_close: bool = False
    loop_detected: bool = False

    infra_error: Optional[str] = None
    aborted: bool = False
    abort_reason: Optional[str] = None
    # A missing terminal usage record cannot release an unverified token allowance.
    budget_charge_tokens: Optional[int] = None

    warmed_min_conf: Optional[float] = None
    # OpenAI-shaped calls ({"id", "type": "function", "function": {"name", "arguments"}}); empty unless tools were sent.
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)

    def to_summary(self) -> Dict[str, Any]:
        summary = {
            "branch_id": self.branch_id,
            "wall_s": round(self.wall_s, 2),
            "ttft_s": round(self.ttft_s, 2),
            "prompt_tokens": self.prompt_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "content_tokens": self.content_tokens,
            "total_gen_tokens": self.total_gen_tokens,
            "cached_tokens": self.cached_tokens,
            "cont_cached_tokens": self.cont_cached_tokens,
            "finish_reason": self.finish_reason,
            "mean_conf": round(self.mean_conf, 3),
            "min_group_conf_64": round(self.min_group_conf_64, 3),
            "tail_conf_10pct": round(self.tail_conf_10pct, 3),
            "mean_chosen_lp": round(self.mean_chosen_lp, 4),
            "pruned_early": self.pruned_early,
            "prune_reason": self.prune_reason,
            "forced_think_close": self.forced_think_close,
            "loop_detected": self.loop_detected,
            "infra_error": self.infra_error,
            "aborted": self.aborted,
            "abort_reason": self.abort_reason,
            "budget_charge_tokens": self.budget_charge_tokens,
        }
        if self.tool_calls:
            summary["tool_calls"] = len(self.tool_calls)
        return summary


def detect_thinking_loop(text: str) -> bool:
    """Detect repetitive n-gram loops or meta-narration stalls inside <think>."""
    n = len(text)
    if n < 1200:
        return False
    tail = text[-1600:]
    # 1. Exact 45-char chunk repeating >= 4 times
    for i in range(0, len(tail) - 45, 25):
        chunk = tail[i : i + 45]
        if len(chunk.strip()) >= 25 and tail.count(chunk) >= 4:
            return True
    # 2. Repeated short line / meta-narration stall ("OK, let's output..." etc.)
    lines = [ln.strip().lower() for ln in tail.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 12:
        last_lines = lines[-12:]
        unique_ratio = len(set(last_lines)) / len(last_lines)
        if unique_ratio <= 0.35:
            return True
    return False


def merge_tool_call_deltas(calls: Dict[int, Dict[str, Any]], deltas: Any) -> None:
    """Accumulate llama-server's streamed tool_calls fragments, keyed by their index."""
    if not isinstance(deltas, list):
        raise ValueError("invalid tool_calls delta")
    for delta in deltas:
        if not isinstance(delta, dict):
            raise ValueError("invalid tool_calls delta")
        call = calls.setdefault(int(delta.get("index", len(calls))), {"id": None, "name": "", "arguments": ""})
        if isinstance(delta.get("id"), str) and delta["id"]:
            call["id"] = delta["id"]
        fn = delta.get("function") or {}
        if not isinstance(fn, dict) or any(v is not None and not isinstance(v, str)
                                           for v in (fn.get("name"), fn.get("arguments"))):
            raise ValueError("invalid tool_calls function delta")
        call["name"] += fn.get("name") or ""
        call["arguments"] += fn.get("arguments") or ""


def finished_tool_calls(calls: Dict[int, Dict[str, Any]], branch_id: str) -> List[Dict[str, Any]]:
    return [{"id": c["id"] or f"{branch_id}_call_{i}", "type": "function",
             "function": {"name": c["name"], "arguments": c["arguments"]}}
            for i, c in ((i, calls[i]) for i in sorted(calls))]


class _Stopped(Exception):
    pass


class _PollingReader(io.RawIOBase):
    """Retry recv *below* HTTP's buffer, preserving partial headers, chunks and SSE lines."""

    def __init__(self, sock, check, interval, deadline):
        self.sock = sock
        # HTTPConnection may close its socket as soon as it sees Connection: close.
        # Hold a file reference for the response's lifetime, as HTTPResponse normally does.
        self.reference = sock.makefile("rb", buffering=0)
        self.check = check
        self.interval = interval
        self.deadline = deadline

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            self.check()
            self.sock.settimeout(max(0.000001, min(self.interval, self.deadline - time.monotonic())))
            try:
                return self.sock.recv_into(buffer)
            except (socket.timeout, TimeoutError):
                self.check()

    def close(self):
        self.reference.close()
        super().close()


class _ResponseSocket:
    def __init__(self, sock, check, interval, deadline):
        self.args = sock, check, interval, deadline

    def makefile(self, mode):
        return io.BufferedReader(_PollingReader(*self.args))


def _events(response, check):
    for raw in response:
        check()
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data = line[5:].lstrip()
            if data == "[DONE]":
                return
            event = json.loads(data)
            if not isinstance(event, dict) or "error" in event:
                raise ValueError(f"invalid stream event: {str(event)[:200]}")
            yield event
    raise ConnectionError("SSE stream ended before terminal event")


class DeepConfClient:
    """Thread-safe llama-server client supporting DeepConf online pruning & forced-</think> recovery."""

    def __init__(self, base_url: str, headers: Dict[str, str], global_abort: Optional[threading.Event] = None,
                 *, vision_enabled: bool = False, native_text_reasoning: bool = False,
                 preserve_reasoning_whitespace: bool = False) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = dict(headers)
        self.global_abort = global_abort
        self.vision_enabled = vision_enabled
        self.native_text_reasoning = native_text_reasoning
        self.preserve_reasoning_whitespace = preserve_reasoning_whitespace

    @contextmanager
    def _response(self, path, payload, check, interval, deadline):
        check()
        url = urlsplit(self.base_url)
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = cls(url.hostname, url.port, timeout=max(0.000001, min(interval, deadline - time.monotonic())))
        conn.response_class = lambda sock, **kw: http.client.HTTPResponse(
            _ResponseSocket(sock, check, interval, deadline), **kw)
        try:
            conn.request("POST", url.path + path, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                         headers={"Content-Type": "application/json", **self.headers})
            with conn.getresponse() as response:
                check()
                if response.status != 200:
                    # The server's own message (e.g. a chat-template exception) is the only clue to the cause.
                    detail = response.read(600).decode("utf-8", "replace").replace("\n", " ")[:300]
                    raise ConnectionError(f"HTTP {response.status} on {path}: {detail}")
                yield response
        except (OSError, http.client.HTTPException):
            check()  # Prefer an active watchdog/deadline over its resulting connection error.
            raise
        finally:
            conn.close()

    def count_prompt_tokens(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        reasoning_effort: str = "high",
        timeout_s: float = 3.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[int]:
        """Ask llama-server (/apply-template + /tokenize) for the exact prompt token count; None on error/timeout."""
        deadline = time.monotonic() + max(0.2, float(timeout_s))

        def check() -> None:
            if self.global_abort is not None and self.global_abort.is_set():
                raise _Stopped("watchdog_abort")
            if cancel_event is not None and cancel_event.is_set():
                raise _Stopped("cancelled")
            if time.monotonic() >= deadline:
                raise _Stopped("tokenize_timeout")

        effort = reasoning_effort if reasoning_effort in ("off", "low", "high", "xhigh") else "high"
        tpl_kwargs: Dict[str, Any] = {"reasoning_effort": effort}
        if effort == "off":
            tpl_kwargs["enable_thinking"] = False
        tpl_payload: Dict[str, Any] = {"messages": messages, "chat_template_kwargs": tpl_kwargs}
        if tools:
            tpl_payload["tools"] = tools
        try:
            with self._response("/apply-template", tpl_payload, check, min(1.5, timeout_s), deadline) as resp:
                rendered = json.load(resp).get("prompt")
            if not isinstance(rendered, str):
                return None
            tok_payload = {"content": rendered, "add_special": False, "with_pieces": False}
            with self._response("/tokenize", tok_payload, check, min(1.5, timeout_s), deadline) as resp:
                data = json.load(resp)
            if isinstance(data.get("tokens"), list):
                return len(data["tokens"])
            if isinstance(data.get("n_tokens"), int):
                return int(data["n_tokens"])
            return None
        except Exception:
            return None

    def warm_slot_prefix(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        *,
        reasoning_effort: str = "high",
        id_slot: int = 0,
        timeout_s: float = 30.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Warm a server slot with ONLY the rendered system+tools prefix (no dummy user turn, n_predict=0).

        On hybrid recurrent models (Qwen4 Gated DeltaNet), ending warmup right at the system+tools boundary
        ensures the recurrent checkpoint sits BEFORE any real user message so turn 1 hits ~100% prefix cache.
        """
        deadline = time.monotonic() + max(0.5, float(timeout_s))

        def check() -> None:
            if self.global_abort is not None and self.global_abort.is_set():
                raise _Stopped("watchdog_abort")
            if cancel_event is not None and cancel_event.is_set():
                raise _Stopped("cancelled")
            if time.monotonic() >= deadline:
                raise _Stopped("warmup_timeout")

        effort = reasoning_effort if reasoning_effort in ("off", "low", "high", "xhigh") else "high"
        tpl_payload: Dict[str, Any] = {
            "messages": messages,
            "chat_template_kwargs": template_kwargs(effort),
            "add_generation_prompt": False,
        }
        if tools:
            tpl_payload["tools"] = tools
        with self._response("/apply-template", tpl_payload, check, min(5.0, timeout_s), deadline) as resp:
            rendered = json.load(resp).get("prompt")
        if not isinstance(rendered, str) or not rendered:
            return False
        # Defense-in-depth: strip any trailing assistant generation prompt if the server ignored add_generation_prompt.
        for suffix in (
            "<|im_start|>assistant\n<think></think>",
            "<|im_start|>assistant\n<think>",
            "<|im_start|>assistant\n",
        ):
            if rendered.endswith(suffix):
                rendered = rendered[: -len(suffix)]
                break
        comp_payload: Dict[str, Any] = {
            "prompt": rendered,
            "n_predict": 0,
            "id_slot": int(id_slot),
            "cache_prompt": True,
            "stream": False,
        }
        with self._response("/completion", comp_payload, check, min(5.0, timeout_s), deadline) as resp:
            resp.read()
        return True

    def generate_trajectory(
        self,
        messages: List[Dict[str, Any]],
        *,
        branch_id: str = "b0",
        reasoning_effort: str = "xhigh",
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        min_p: float = 0.0,
        seed: int = 42,
        max_tokens: int = 8192,
        reasoning_cap: Optional[int] = None,
        answer_budget_on_force: int = 3072,
        enable_loop_guard: bool = True,
        min_conf_threshold: Optional[float] = None,
        min_warmup_tokens: int = 256,
        shadow_confidence: bool = False,
        cancel_event: Optional[threading.Event] = None,
        cache_prompt: bool = True,
        timeout: Optional[float] = None,
        deadline_monotonic: Optional[float] = None,
        socket_read_timeout_s: float = 5.0,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
        logprobs: bool = True,
        id_slot: Optional[int] = None,
    ) -> TrajectoryResult:
        """With every new keyword left at its default the request body is exactly the pre-V7 one.

        ``tools`` / ``tool_choice`` are passed through; streamed ``delta.tool_calls`` are collected into
        ``TrajectoryResult.tool_calls``. When thinking must be cut short, a tool-enabled request continues on
        the chat endpoint with the same tools (the raw-prompt path would drop both the tool definitions and the
        server's tool-call parsing). ``logprobs=False`` drops the top-20 candidates the DeepConf signals need.
        ``id_slot`` pins the request to one server slot so its cached prefix survives other traffic.
        The local workbench can opt into native in-stream reasoning cutoff for plain text requests.
        """
        if reasoning_effort not in {"low", "high", "xhigh", "off"}:
            raise ValueError("unsupported reasoning_effort")
        if tools is not None and (not isinstance(tools, list) or not tools):
            raise ValueError("tools must be a nonempty list")
        if id_slot is not None and (not isinstance(id_slot, int) or isinstance(id_slot, bool) or id_slot < 0):
            raise ValueError("id_slot must be a nonnegative integer")
        image_messages = []
        for index, message in enumerate(messages):
            content = message.get("content")
            if isinstance(content, list) and split_chat_content(content)[1]:
                if not self.vision_enabled or message.get("role") != "user":
                    raise ValueError("image inputs require a vision-enabled client and user message")
                image_messages.append(index)
        chat_continuation = bool(image_messages) or tools is not None
        use_native_budget = (reasoning_cap is not None and reasoning_effort != "off"
                             and (tools is not None or (self.native_text_reasoning and not chat_continuation)))
        native_text = use_native_budget and not chat_continuation
        image_reserve = 0
        if chat_continuation and (reasoning_cap is not None or enable_loop_guard):
            image_reserve = max(0, min(answer_budget_on_force, max_tokens // 2))
        first_request_cap = max_tokens - image_reserve
        body: Dict[str, Any] = {
            "messages": messages,
            "chat_template_kwargs": template_kwargs(reasoning_effort),
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.0,
            "seed": seed,
            "max_tokens": first_request_cap,
            "stream": True,
            "stream_options": {"include_usage": True},
            "logprobs": True,
            "top_logprobs": 20,
            "cache_prompt": cache_prompt,
        }
        if not logprobs:
            del body["logprobs"], body["top_logprobs"]
        if tools is not None:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        raw_reasoning = self.preserve_reasoning_whitespace and tools is not None and reasoning_effort != "off"
        if raw_reasoning:
            # The server's default parser trims the thought before exposing it to the client.
            # Keep native tool parsing, but separate the raw thought on our side before replaying it.
            body["reasoning_format"] = "none"
        raw_think_start = raw_reasoning
        pending_think_marker = ""
        client_cap = reasoning_cap
        if use_native_budget:
            body["reasoning_budget_tokens"] = int(reasoning_cap)
            # Give the server a short window to emit its in-stream transition before trying a continuation.
            client_cap += min(256, max(16, client_cap // 4))
        if id_slot is not None:
            body["id_slot"] = id_slot
        if not math.isfinite(socket_read_timeout_s) or socket_read_timeout_s <= 0:
            raise ValueError("socket_read_timeout_s must be finite and positive")
        if any(bound is not None and not math.isfinite(bound) for bound in (timeout, deadline_monotonic)):
            raise ValueError("request timeout and deadline must be finite")
        t0 = time.monotonic()
        deadline = deadline_monotonic
        if timeout is not None:
            request_deadline = t0 + timeout
            deadline = request_deadline if deadline is None else min(deadline, request_deadline)
        if deadline is None:
            # Standalone calls still need a hard limit when the caller supplies neither bound.
            deadline = t0 + _DEFAULT_UNSCOPED_TIMEOUT_S

        def check():
            if self.global_abort is not None and self.global_abort.is_set():
                raise _Stopped("watchdog_live_abort")
            if time.monotonic() >= deadline:
                raise _Stopped("deadline_exceeded")
            if cancel_event is not None and cancel_event.is_set():
                raise _Stopped("sibling_early_exit")

        def response(path, payload):
            return self._response(path, payload, check, socket_read_timeout_s, deadline)

        def progress(phase, reasoning_delta=None, content_delta=None):
            # The *_delta keys carry the new text (V7 Phase 4 live view); older callers just ignore them.
            if progress_cb is not None:
                update = {"branch_id": branch_id, "phase": phase,
                          "reasoning_tokens": r_toks, "content_tokens": c_toks, "tool_tokens": t_toks}
                if reasoning_delta:
                    update["reasoning_delta"] = reasoning_delta
                if content_delta:
                    update["content_delta"] = content_delta
                progress_cb(update)

        first_t: Optional[float] = None
        calls: Dict[int, Dict[str, Any]] = {}
        r_parts: List[str] = []
        c_parts: List[str] = []
        r_toks = 0
        c_toks = 0
        t_toks = 0  # streamed tool-call argument chunks (~1 token each): live speed only, not accounting
        prompt_tokens = 0
        server_comp_tokens = None
        continuation_tokens = None
        cached_tokens = 0
        cont_cached_tokens = 0
        finish_reason = "unknown"

        confs: List[float] = []
        chosen_lps: List[float] = []
        win64_buf: List[float] = []
        win64_sum = 0.0
        min_group_conf = float("inf")
        group_confs: List[float] = []
        warmed_min = None

        pruned_early = False
        prune_reason: Optional[str] = None
        loop_detected = False
        need_force_close = False

        abort_reason = infra_error = None
        forced_close = False
        first_charge = None
        cont_budget = answer_budget_on_force
        try:
            with response("/v1/chat/completions", body) as resp:
                for ev in _events(resp, check):
                    if ev.get("usage"):
                        u = ev["usage"]
                        prompt_tokens = int(u.get("prompt_tokens") or prompt_tokens)
                        if u.get("completion_tokens") is not None:
                            server_comp_tokens = int(u["completion_tokens"])
                        ptd = u.get("prompt_tokens_details") or {}
                        if ptd.get("cached_tokens") is not None:
                            cached_tokens = int(ptd["cached_tokens"])
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
                    delta = ch.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    cc = delta.get("content")
                    if any(part is not None and not isinstance(part, str) for part in (rc, cc)):
                        raise ValueError("invalid text in chat delta")
                    if raw_reasoning and rc:
                        raw_reasoning = False  # An engine may already separate the reasoning.
                    if raw_reasoning and cc:
                        chunk = pending_think_marker + cc
                        if raw_think_start and len(chunk) < len(_THINK_START) and _THINK_START.startswith(chunk):
                            pending_think_marker = chunk
                            cc = ""
                        else:
                            if raw_think_start:
                                # Some chat responses echo the opening marker already present in the prompt.
                                chunk = chunk.removeprefix(_THINK_START)
                                raw_think_start = False
                            rc, closed, cc = chunk.partition(_THINK_END)
                            pending_think_marker = ""
                            raw_reasoning = not closed
                            if raw_reasoning:
                                for size in range(min(len(chunk), len(_THINK_END) - 1), 0, -1):
                                    if chunk.endswith(_THINK_END[:size]):
                                        pending_think_marker = chunk[-size:]
                                        rc = chunk[:-size]
                                        break
                    if (rc or cc) and first_t is None:
                        first_t = time.monotonic()
                    if rc:
                        r_parts.append(rc)
                        r_toks += 1
                    if cc:
                        c_parts.append(cc)
                        c_toks += 1
                    if rc or cc:
                        progress("chat", rc, cc)
                    if delta.get("tool_calls") is not None:
                        merge_tool_call_deltas(calls, delta["tool_calls"])
                        t_toks += 1
                        if first_t is None:
                            first_t = time.monotonic()
                        progress("tool_call")

                    lp_items = (ch.get("logprobs") or {}).get("content") or []
                    for item in lp_items:
                        lp = item.get("logprob")
                        if lp is not None:
                            chosen_lps.append(float(lp))
                        tops = item.get("top_logprobs") or []
                        if tops:
                            # DeepConf token confidence: C_i = -(1/k) * sum log P_j (higher = sharper/more confident)
                            c_i = -sum(float(t["logprob"]) for t in tops) / len(tops)
                            confs.append(c_i)
                            win64_buf.append(c_i)
                            win64_sum += c_i
                            if len(win64_buf) > 64:
                                win64_sum -= win64_buf.pop(0)
                            if len(win64_buf) == 64:
                                g = win64_sum / 64.0
                                group_confs.append(g)
                                if shadow_confidence and len(confs) >= min_warmup_tokens:
                                    warmed_min = g if warmed_min is None else min(g, warmed_min)
                                if g < min_group_conf:
                                    min_group_conf = g

                    # Online DeepConf low-confidence pruning (only if threshold configured and warmed up)
                    if (
                        min_conf_threshold is not None
                        and len(confs) >= min_warmup_tokens
                        and len(win64_buf) == 64
                        and (win64_sum / 64.0) < min_conf_threshold
                    ):
                        pruned_early = True
                        prune_reason = f"deepconf_low_conf({win64_sum / 64.0:.2f}<{min_conf_threshold:.2f})"
                        finish_reason = "pruned_deepconf"
                        break

                    # Periodic thinking-loop check every 64 reasoning tokens (cheap!)
                    if enable_loop_guard and c_toks == 0 and not calls and r_toks > 0 and r_toks % 64 == 0:
                        if detect_thinking_loop("".join(r_parts[-400:])):
                            loop_detected = True
                            need_force_close = True
                            finish_reason = "loop_forced_close"
                            break

                    # Reasoning budget cap -> graceful forced </think> continuation.
                    if client_cap is not None and c_toks == 0 and not calls and r_toks >= client_cap:
                        need_force_close = True
                        finish_reason = "budget_forced_close"
                        break

                if pending_think_marker:
                    r_parts.append(pending_think_marker)
                    r_toks += 1
                    progress("chat", pending_think_marker)
                # Recover if the stream ended in thinking before the client observed its cap.
                if (
                    not pruned_early
                    and not need_force_close
                    and (finish_reason == "length" or (native_text and finish_reason == "stop"))
                    and c_toks == 0
                    and not calls
                    and r_toks > 0
                    and reasoning_cap is not None
                    and answer_budget_on_force > 0
                ):
                    need_force_close = True
                    finish_reason = "budget_forced_close"

            if need_force_close and not pruned_early:
                forced_close = True
                # Conservatively charge streamed reasoning tokens (+small in-flight cushion when server omitted usage)
                # and cap continuation n_predict so first_call + continuation never exceeds max_tokens.
                first_charge = (
                    server_comp_tokens
                    if server_comp_tokens is not None
                    else min(max_tokens, r_toks + (16 if max_tokens > r_toks + 16 else 0))
                )
                cont_budget = min(answer_budget_on_force, max(1, max_tokens - first_charge))
                if native_text and first_charge >= max_tokens:
                    cont_budget = 0
                    finish_reason = "forced_close_length"
                if chat_continuation:
                    # The raw completion endpoint would lose the image embeddings, the tool definitions and the
                    # server's tool-call parsing, so continue on the chat endpoint with thinking switched off.
                    if server_comp_tokens is None:
                        first_charge = first_request_cap
                    cont_budget = min(image_reserve, max_tokens - first_charge)
                    if cont_budget > 0:
                        if tools is not None:
                            # Keep the thinking done so far (the template preserves it) and ask for action.
                            revised_messages = [*messages, {"role": "assistant", "content": "",
                                                            "reasoning_content": "".join(r_parts)},
                                                {"role": "user", "content": "[Thinking budget reached. Act now: "
                                                 "call a tool or give the complete final answer.]"}]
                        else:
                            index = image_messages[-1]
                            message = messages[index]
                            revised = dict(message, content=message["content"] + [{
                                "type": "text", "text": "Provide the complete final answer directly now.",
                            }])
                            revised_messages = [*messages[:index], revised, *messages[index + 1:]]
                        payload = dict(body, messages=revised_messages,
                                       chat_template_kwargs=template_kwargs("off"),
                                       max_tokens=cont_budget, temperature=min(temperature, 0.7))
                        # The changed effort rewrites the template prefix. Let the server choose a slot
                        # instead of directing the continuation back to the caller's warm slot.
                        payload.pop("id_slot", None)
                        finish_reason = "forced_close_stop"
                        with response("/v1/chat/completions", payload) as resp:
                            for ev in _events(resp, check):
                                usage = ev.get("usage") or {}
                                if usage.get("completion_tokens") is not None:
                                    continuation_tokens = int(usage["completion_tokens"])
                                cont_cached_tokens = int((usage.get("prompt_tokens_details") or {})
                                                         .get("cached_tokens", cont_cached_tokens))
                                for choice in ev.get("choices") or []:
                                    if choice.get("finish_reason") == "length":
                                        finish_reason = "forced_close_length"
                                    cdelta = choice.get("delta") or {}
                                    content = cdelta.get("content")
                                    if content:
                                        c_parts.append(content)
                                        c_toks += 1
                                        progress("continuation", None, content)
                                    if cdelta.get("tool_calls") is not None:
                                        merge_tool_call_deltas(calls, cdelta["tool_calls"])
                    else:
                        cont_budget = 0
                        finish_reason = "forced_close_length"
            if need_force_close and not pruned_early and not chat_continuation and (not native_text or cont_budget > 0):
                template = {"messages": messages, "chat_template_kwargs": body["chat_template_kwargs"]}
                with response("/apply-template", template) as resp:
                    base_prompt = json.load(resp)["prompt"]
                reasoning = "".join(r_parts)
                if loop_detected and len(reasoning) > 800:
                    reasoning = reasoning[:-400]
                payload = {
                    "prompt": base_prompt + reasoning + "\n[Emit the complete final answer now.]\n</think>\n",
                    "n_predict": cont_budget,
                    "temperature": min(temperature, 0.7), "top_p": top_p, "top_k": top_k,
                    "seed": seed, "cache_prompt": cache_prompt, "stop": ["<|im_end|>"], "stream": True,
                }
                finish_reason = "forced_close_stop"
                with response("/completion", payload) as resp:
                    for ev in _events(resp, check):
                        if ev.get("content"):
                            if not isinstance(ev["content"], str):
                                raise ValueError("invalid continuation text")
                            c_parts.append(ev["content"])
                            c_toks += 1
                            progress("continuation", None, ev["content"])
                        if ev.get("stop"):
                            if ev.get("tokens_predicted") is not None:
                                continuation_tokens = c_toks = int(ev["tokens_predicted"])
                            cont_cached_tokens = int(ev.get("tokens_cached") or 0)
                            if ev.get("stopped_limit") or ev.get("stop_type") == "limit":
                                finish_reason = "forced_close_length"
                            break
            check()
        except _Stopped as exc:
            abort_reason = str(exc)
            infra_error = None if abort_reason == "sibling_early_exit" else abort_reason
            finish_reason = {"sibling_early_exit": "cancelled", "deadline_exceeded": "wall_timeout",
                             "watchdog_live_abort": "watchdog_abort"}[abort_reason]
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            abort_reason = "transport_error"
            infra_error = f"{type(exc).__name__}: {exc}"
            finish_reason = "infra_error"
        if abort_reason:
            pruned_early, prune_reason = True, abort_reason

        elapsed = time.monotonic() - t0
        ttft = (first_t - t0) if first_t is not None else elapsed
        mean_conf = (sum(confs) / len(confs)) if confs else 0.0
        mean_lp = (sum(chosen_lps) / len(chosen_lps)) if chosen_lps else -10.0
        if min_group_conf == float("inf"):
            min_group_conf = mean_conf
        if group_confs:
            s_gc = sorted(group_confs)
            k10 = max(1, len(s_gc) // 10)
            tail_conf = sum(s_gc[:k10]) / k10
        else:
            tail_conf = mean_conf

        total_gen = r_toks + c_toks if server_comp_tokens is None else server_comp_tokens + (c_toks if forced_close else 0)
        if chat_continuation and continuation_tokens is not None:
            total_gen = (server_comp_tokens if server_comp_tokens is not None else r_toks) + continuation_tokens
        if forced_close:
            base_charge = first_charge if first_charge is not None else min(max_tokens, r_toks)
            charge = min(
                max_tokens,
                base_charge + (cont_budget if continuation_tokens is None else continuation_tokens),
            )
        else:
            charge = max_tokens if server_comp_tokens is None else server_comp_tokens
        return TrajectoryResult(
            branch_id=branch_id,
            content="".join(c_parts),
            reasoning="".join(r_parts),
            wall_s=elapsed,
            ttft_s=ttft,
            prompt_tokens=prompt_tokens,
            reasoning_tokens=r_toks,
            content_tokens=c_toks,
            total_gen_tokens=total_gen,
            cached_tokens=cached_tokens,
            cont_cached_tokens=cont_cached_tokens,
            finish_reason=finish_reason,
            mean_conf=mean_conf,
            min_group_conf_64=min_group_conf,
            tail_conf_10pct=tail_conf,
            mean_chosen_lp=mean_lp,
            pruned_early=pruned_early,
            prune_reason=prune_reason,
            forced_think_close=forced_close,
            loop_detected=loop_detected,
            aborted=bool(abort_reason), abort_reason=abort_reason, infra_error=infra_error,
            budget_charge_tokens=charge,
            warmed_min_conf=warmed_min,
            tool_calls=finished_tool_calls(calls, branch_id) if not abort_reason else [],
        )

    def generate_parallel(
        self,
        branch_specs: List[Dict[str, Any]],
        *,
        max_workers: int = 4,
        cancel_event: Optional[threading.Event] = None,
        deadline_monotonic: Optional[float] = None,
    ) -> List[TrajectoryResult]:
        results = self.generate_parallel_race(branch_specs, max_workers=max_workers,
                                              cancel_event=cancel_event, deadline_monotonic=deadline_monotonic)
        return [r for r in results if r is not None]

    def generate_parallel_race(self, branch_specs, *, max_workers=4, early_stop_fn=None,
                               cancel_event=None, deadline_monotonic=None) -> List[Optional[TrajectoryResult]]:
        if not branch_specs:
            return []
        results = [None] * len(branch_specs)
        race_cancel = threading.Event()
        completed = queue.Queue()

        def propagate():
            if ((cancel_event is not None and cancel_event.is_set())
                    or (self.global_abort is not None and self.global_abort.is_set())
                    or (deadline_monotonic is not None and time.monotonic() >= deadline_monotonic)):
                race_cancel.set()

        class CombinedEvent:
            def __init__(self, local):
                self.local = local

            def is_set(self):
                return race_cancel.is_set() or self.local.is_set()

        def run(spec):
            kwargs = dict(spec["kwargs"])
            local = kwargs.get("cancel_event")
            kwargs["cancel_event"] = race_cancel if local is None else CombinedEvent(local)
            kwargs["socket_read_timeout_s"] = min(5.0, kwargs.get("socket_read_timeout_s", 5.0))
            if deadline_monotonic is not None:
                local_deadline = kwargs.get("deadline_monotonic")
                kwargs["deadline_monotonic"] = min(deadline_monotonic, local_deadline) if local_deadline is not None else deadline_monotonic
            return self.generate_trajectory(spec["messages"], **kwargs)

        propagate()
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(results))) as pool:
            try:
                for idx, spec in enumerate(branch_specs):
                    future = pool.submit(run, spec)
                    future.add_done_callback(lambda f, i=idx: completed.put((i, f)))
                remaining = len(results)
                while remaining:
                    propagate()
                    try:
                        idx, future = completed.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    remaining -= 1
                    results[idx] = future.result()
                    if early_stop_fn and not race_cancel.is_set() and early_stop_fn(idx, results[idx], results.copy()):
                        race_cancel.set()
            finally:
                race_cancel.set()
        return results
