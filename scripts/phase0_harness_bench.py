"""Phase 0 measurement bench for the V7 Ultra Harness (see docs/V7_ULTRA_HARNESS_PROPOSAL.md, section 5).

Answers, with real numbers, the questions the harness design depends on:
  help       which llama-server flags this backend build offers (slot save, prompt cache, ...)
  props      server properties and the chat template actually in use
  template   whether the template re-renders earlier reasoning / tool calls (prefix-cache stability)
  prefill    long-prompt prefill speed and prefix reuse on this hybrid (SSM + attention) model
  decode     4-way and 1-way decode speed with and without top-20 logprobs
  toolloop   multi-turn tool-calling loop: parse rate and per-turn cached tokens, with/without reasoning echo
  format     large file delivered through JSON tool arguments vs. fenced block + short tool call
  survival   does the coordinator's cache survive a wave of sub-agents (unpinned vs. slot-pinned)
  image      image token cost and response (vision profile only)

Server profiles (each under the full LMStudioCoordinator GPU lease, memory watchdog and orphan guard):
  A  benchmark substrate: --parallel 4, ctx 65536, q8_0, no vision
  B  Ultra candidate:     --parallel 5, ctx 131072, q8_0, no vision
  C  Ultra + eyes:        --parallel 5, ctx 131072, q8_0, vision
  L  long context + eyes: --parallel 5, ctx 262144, q8_0, vision (user asked for 150K+ per conversation)
  M  long context + eyes: --parallel 5, ctx 196608, q8_0, vision (fallback when L does not fit)
A sustained free-memory reading below 15% stops the current profile and skips the remaining (larger) ones.
Results go to a new eval/results/phase0_harness_bench_<timestamp>.json (never overwritten), raw stream
transcripts to eval/results/phase0_raw_<timestamp>/.

    python3 -I scripts/phase0_harness_bench.py                       # everything (~1-1.5 h)
    python3 -I scripts/phase0_harness_bench.py --profiles A --probes prefill,toolloop
    python3 -I scripts/phase0_harness_bench.py --dry-run-url http://127.0.0.1:PORT   # offline, no model
"""
from __future__ import annotations

import argparse
import ast
import base64
import concurrent.futures
import datetime
import hashlib
import json
import operator
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient, _events, template_kwargs  # noqa: E402
from src.verifiers.sandbox import run_node_sandboxed  # noqa: E402

PROFILES = {
    "A": {"parallel": 4, "ctx_size": 65536, "vision": False},
    "B": {"parallel": 5, "ctx_size": 131072, "vision": False},
    "C": {"parallel": 5, "ctx_size": 131072, "vision": True},
    "L": {"parallel": 5, "ctx_size": 262144, "vision": True},
    "M": {"parallel": 5, "ctx_size": 196608, "vision": True},
}
PROFILE_PROBES = {
    "A": ["props", "template", "prefill", "decode", "toolloop", "format", "survival"],
    "B": ["props", "survival", "slotsave"],
    "C": ["props", "image", "survival"],
    "L": ["props", "longctx", "survival", "image"],
    "M": ["props", "longctx", "survival", "image"],
}
HELP_FLAGS = ("--slot-save-path", "--cache-ram", "--cache-reuse", "--swa-full", "--ctx-checkpoints", "--slots",
              "--no-slots", "--reasoning-format", "--reasoning-budget", "--image-max-tokens", "--image-min-tokens",
              "--no-mmproj-offload", "--kv-unified", "--slot-prompt-similarity", "--jinja", "--chat-template-kwargs",
              "--parallel-tool-calls", "--context-shift", "--no-context-shift")
SOFT_FREE_PCT = 15
SOFT_SAMPLES = 3
COOL_S = 15.0
SCREENSHOT = ROOT / "tests/fixtures/screenshots/dev_deliv_01_native_xhigh_s42.png"


class BenchStop(Exception):
    """The watchdog, the soft-pressure rule or a deadline ended the current profile."""


# ----------------------------------------------------------------------------------------------- helpers
def assemble(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fold OpenAI-style chat stream chunks (llama-server flavour) into one response."""
    out: Dict[str, Any] = {"content": "", "reasoning": "", "tool_calls": [], "finish_reason": None,
                           "usage": None, "timings": None, "n_events": len(events)}
    calls: Dict[int, Dict[str, Any]] = {}
    for ev in events:
        if ev.get("usage"):
            out["usage"] = ev["usage"]
        if ev.get("timings"):
            out["timings"] = ev["timings"]
        for ch in ev.get("choices") or []:
            if ch.get("finish_reason"):
                out["finish_reason"] = ch["finish_reason"]
            delta = ch.get("delta") or {}
            out["content"] += delta.get("content") or ""
            out["reasoning"] += delta.get("reasoning_content") or ""
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(int(tc.get("index", 0)), {"id": None, "name": "", "arguments": "",
                                                                  "fragments": 0})
                slot["fragments"] += 1
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
    out["tool_calls"] = [calls[i] for i in sorted(calls)]
    return out


def cached_tokens(resp: Dict[str, Any]) -> Optional[int]:
    timings = resp.get("timings") or {}
    if timings.get("cache_n") is not None:
        return int(timings["cache_n"])
    details = (resp.get("usage") or {}).get("prompt_tokens_details") or {}
    return int(details["cached_tokens"]) if details.get("cached_tokens") is not None else None


def prompt_tokens(resp: Dict[str, Any]) -> Optional[int]:
    usage = resp.get("usage") or {}
    if usage.get("prompt_tokens") is not None:
        return int(usage["prompt_tokens"])
    timings = resp.get("timings") or {}
    if timings.get("prompt_n") is not None:
        return int(timings["prompt_n"]) + int(timings.get("cache_n") or 0)
    return None


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_calc(expression: str):
    """Integer/float arithmetic only; anything else is an error string for the model to read."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if abs(left) > 10 ** 30 or abs(right) > 10 ** 30:
                raise ValueError("operand too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only + - * / // % on numbers are allowed")
    if not isinstance(expression, str) or len(expression) > 200:
        return "error: expression must be a short string"
    try:
        return ev(ast.parse(expression, mode="eval"))
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError) as exc:
        return f"error: {exc}"


_FENCE = re.compile(r"```(?:javascript|js)[^\n]*\n(.*?)```", re.S)


def first_js_block(text: str) -> Optional[str]:
    match = _FENCE.search(text or "")
    return match.group(1) if match else None


def leaked_tool_text(resp: Dict[str, Any]) -> bool:
    hay = (resp.get("content") or "") + (resp.get("reasoning") or "")
    return bool(re.search(r"<tool_call>|<function=|\"name\"\s*:\s*\"(?:write_file|save_block|calculator)\"", hay))


_WORDS = ("amber basil cedar delta ember fjord granite harbor island jasper kelp lantern meadow nickel orchid "
          "pepper quartz river saffron timber umber violet willow xenon yarrow zephyr anchor beacon canyon dune "
          "estuary falcon glacier hollow inlet juniper kestrel lagoon mesa nectar").split()


def filler(n_lines: int, tag: str, seed: int) -> str:
    rng = random.Random(f"{tag}:{seed}")
    return "\n".join(f"{tag}-{i:05d}: " + " ".join(rng.choice(_WORDS) for _ in range(12)) for i in range(n_lines))


def summarize_samples(samples) -> Dict[str, Any]:
    if not samples:
        return {"n": 0}
    return {"n": len(samples), "min_free_pct": min(s.free_pct for s in samples),
            "max_rss_gib": round(max((s.server_rss_gib or 0.0) for s in samples), 3),
            "max_swap_used_mib": round(max(s.swap_used_mib for s in samples), 1),
            "last_free_pct": samples[-1].free_pct}


# ----------------------------------------------------------------------------------------------- bench
class Bench:
    def __init__(self, base_url: str, headers: Dict[str, str], raw_dir: Path, monitor=None, seed: int = 7):
        self.base_url = base_url.rstrip("/")
        self.headers = dict(headers)
        self.raw_dir = raw_dir
        self.monitor = monitor
        self.abort = monitor.abort_event if monitor is not None else threading.Event()
        self.client = DeepConfClient(self.base_url, self.headers, self.abort)
        self.samples: List[Any] = []
        self.soft_stopped = False
        self.seed = seed
        self._tok_per_line: Optional[float] = None
        self.cool_scale = 1.0
        self._lock = threading.Lock()

    # -- safety
    def pressure_check(self) -> None:
        if self.monitor is not None:
            with self._lock:
                self.samples.extend(self.monitor.drain_samples())
                tail = self.samples[-SOFT_SAMPLES:]
            if self.abort.is_set():
                raise BenchStop(f"watchdog_abort: {self.monitor.last_error}")
            if len(tail) == SOFT_SAMPLES and all(s.free_pct < SOFT_FREE_PCT for s in tail):
                self.soft_stopped = True
                raise BenchStop(f"soft_pressure: free_pct {[s.free_pct for s in tail]} < {SOFT_FREE_PCT}%")

    def cool(self, seconds: float = COOL_S) -> None:
        end = time.monotonic() + seconds * self.cool_scale
        while time.monotonic() < end:
            self.pressure_check()
            time.sleep(min(1.0, max(0.0, end - time.monotonic())))

    # -- transport
    def get(self, path: str) -> Dict[str, Any]:
        req = urllib.request.Request(self.base_url + path, headers=self.headers)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return {"status": r.status, "json": json.load(r)}
        except urllib.error.HTTPError as exc:
            return {"status": exc.code, "json": None}
        except (OSError, ValueError) as exc:
            return {"status": None, "error": f"{type(exc).__name__}: {exc}", "json": None}

    def post(self, path: str, payload: Dict[str, Any], timeout: float = 120.0) -> Any:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **self.headers})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)

    def chat(self, messages, *, tools=None, effort="off", max_tokens=256, id_slot=None, logprobs=False,
             ignore_eos=False, temperature=0.6, seed=None, deadline_s=1200.0, raw_name=None) -> Dict[str, Any]:
        self.pressure_check()
        body: Dict[str, Any] = {
            "messages": messages, "chat_template_kwargs": template_kwargs(effort),
            "temperature": temperature, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "seed": self.seed if seed is None else seed, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "cache_prompt": True,
        }
        if tools is not None:
            body["tools"] = tools
        if id_slot is not None:
            body["id_slot"] = id_slot
        if logprobs:
            body.update(logprobs=True, top_logprobs=20)
        if ignore_eos:
            body["ignore_eos"] = True
        deadline = time.monotonic() + deadline_s

        def check():
            if self.abort.is_set():
                raise BenchStop("watchdog_abort")
            if time.monotonic() >= deadline:
                raise BenchStop("request_deadline")

        events: List[Dict[str, Any]] = []
        t0 = time.monotonic()
        with self.client._response("/v1/chat/completions", body, check, 5.0, deadline) as resp:
            for ev in _events(resp, check):
                events.append(ev)
        out = assemble(events)
        out["wall_s"] = round(time.monotonic() - t0, 3)
        if raw_name:
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            (self.raw_dir / f"{raw_name}.json").write_text(json.dumps(
                {"request": {k: v for k, v in body.items() if k != "messages"}, "messages": messages,
                 "events": events}, ensure_ascii=False), encoding="utf-8")
        return out

    def parallel(self, jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(self.chat, **job) for job in jobs]
            return [f.result() for f in futures]

    def lines_for(self, tokens: int) -> int:
        if self._tok_per_line is None:
            sample = filler(200, "cal", self.seed)
            try:
                n = len(self.post("/tokenize", {"content": sample})["tokens"])
            except (OSError, ValueError, KeyError):
                n = 200 * 30
            self._tok_per_line = max(1.0, n / 200.0)
        return max(1, int(tokens / self._tok_per_line))

    # -- probes
    def probe_props(self) -> Dict[str, Any]:
        props = self.get("/props")
        slots = self.get("/slots")
        data = props.get("json") or {}
        template = data.get("chat_template") or ""
        if template:
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            (self.raw_dir / "chat_template.jinja").write_text(template, encoding="utf-8")
        keep = {k: data.get(k) for k in ("total_slots", "model_path", "build_info", "modalities", "n_ctx")}
        dgs = data.get("default_generation_settings") or {}
        keep["n_ctx_per_slot"] = dgs.get("n_ctx")
        models = self.get("/v1/models").get("json") or {}
        meta = [m.get("meta") for m in (models.get("data") or []) if isinstance(m, dict) and m.get("meta")]
        keep["model_meta"] = meta[0] if meta else None  # n_ctx_train: the model's own trained context length
        return {"props_status": props.get("status"), "props": keep,
                "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest() if template else None,
                "chat_template_chars": len(template),
                "template_mentions": {k: (k in template) for k in ("reasoning_content", "tool_calls", "<think>",
                                                                    "<tool_call>", "<function=", "tools")},
                "slots_status": slots.get("status"),
                "slots_count": len(slots["json"]) if isinstance(slots.get("json"), list) else None,
                "slots_keys": sorted(slots["json"][0].keys()) if isinstance(slots.get("json"), list)
                and slots["json"] and isinstance(slots["json"][0], dict) else None}

    def probe_template(self) -> Dict[str, Any]:
        tools = [{"type": "function", "function": {"name": "calculator", "description": "Evaluate arithmetic.",
                                                   "parameters": {"type": "object", "properties": {
                                                       "expression": {"type": "string"}}, "required": ["expression"]}}}]
        call = {"id": "call_1", "type": "function",
                "function": {"name": "calculator", "arguments": json.dumps({"expression": "6*7"})}}
        base = [{"role": "system", "content": "SYS-MARKER"}, {"role": "user", "content": "USER-MARKER"}]
        with_r = base + [{"role": "assistant", "content": "", "reasoning_content": "REASONING-MARKER-1",
                          "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": "call_1", "content": "42"}]
        without_r = base + [{"role": "assistant", "content": "", "tool_calls": [call]},
                            {"role": "tool", "tool_call_id": "call_1", "content": "42"}]
        after_user = with_r + [{"role": "assistant", "content": "It is 42.", "reasoning_content": "REASONING-MARKER-2"},
                               {"role": "user", "content": "NEXT-USER"}]
        out: Dict[str, Any] = {}
        renders = {}
        for name, msgs in (("with_reasoning", with_r), ("without_reasoning", without_r), ("after_next_user", after_user)):
            for effort in ("off", "high"):
                try:
                    prompt = self.post("/apply-template", {"messages": msgs, "tools": tools,
                                                           "chat_template_kwargs": template_kwargs(effort)})["prompt"]
                except (OSError, ValueError, KeyError) as exc:
                    out[f"{name}_{effort}"] = {"error": f"{type(exc).__name__}: {exc}"}
                    continue
                renders[f"{name}_{effort}"] = prompt
                out[f"{name}_{effort}"] = {
                    "chars": len(prompt), "has_reasoning_1": "REASONING-MARKER-1" in prompt,
                    "has_reasoning_2": "REASONING-MARKER-2" in prompt,
                    "tools_before_user": 0 <= prompt.find("calculator") < prompt.find("USER-MARKER"),
                }
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        (self.raw_dir / "template_renders.json").write_text(json.dumps(renders, ensure_ascii=False, indent=1),
                                                            encoding="utf-8")
        a, b = renders.get("with_reasoning_high"), renders.get("after_next_user_high")
        out["history_prefix_stable"] = bool(a and b and b.startswith(a.rsplit("<|im_start|>assistant", 1)[0]))
        out["effort_changes_prefix"] = (renders.get("with_reasoning_off", "")[:200]
                                        != renders.get("with_reasoning_high", "")[:200])
        return out

    def probe_prefill(self) -> Dict[str, Any]:
        out = {}
        for target in (2000, 8000, 32000):
            text = filler(self.lines_for(target), f"pre{target}", self.seed)
            msgs = [{"role": "user", "content": text + "\n\nReply with the single word OK."}]
            cold = self.chat(msgs, max_tokens=2, temperature=0.0, id_slot=0)
            warm = self.chat(msgs, max_tokens=2, temperature=0.0, id_slot=0)
            extended = self.chat([{"role": "user", "content": text + "\n" + filler(self.lines_for(300), "ext", 1)
                                   + "\n\nReply with the single word OK."}], max_tokens=2, temperature=0.0, id_slot=0)
            out[str(target)] = {
                name: {"prompt_tokens": prompt_tokens(r), "cached": cached_tokens(r),
                       "prompt_ms": (r.get("timings") or {}).get("prompt_ms"),
                       "prompt_per_second": (r.get("timings") or {}).get("prompt_per_second"), "wall_s": r["wall_s"]}
                for name, r in (("cold", cold), ("repeat", warm), ("extended", extended))}
            self.cool(5.0)
        return out

    def probe_longctx(self) -> Dict[str, Any]:
        """One conversation as long as the user wants (150K+): prefill speed, memory, and whether a fact
        placed at the very start is still recalled at the end."""
        n_ctx = int(((self.get("/props").get("json") or {}).get("default_generation_settings") or {}).get("n_ctx") or 0)
        out: Dict[str, Any] = {"n_ctx_per_slot": n_ctx}
        for target in (64000, 128000, 160000):
            if n_ctx and target + 2000 > n_ctx:
                out[str(target)] = {"skipped": f"slot context {n_ctx} too small"}
                continue
            secret = f"{random.Random(target).randrange(10**7, 10**8)}"
            text = (f"Remember this access code: {secret}.\n" + filler(self.lines_for(target), f"long{target}", self.seed)
                    + "\n\nWhat was the access code given at the very beginning? Reply with the number only.")
            r = self.chat([{"role": "user", "content": text}], max_tokens=24, temperature=0.0, id_slot=0,
                          deadline_s=3600.0)
            self.pressure_check()
            tail = self.samples[-3:]
            out[str(target)] = {"prompt_tokens": prompt_tokens(r), "prompt_ms": (r.get("timings") or {}).get("prompt_ms"),
                                "prompt_per_second": (r.get("timings") or {}).get("prompt_per_second"),
                                "wall_s": r["wall_s"], "answer": (r.get("content") or "")[:60],
                                "recalled": secret in (r.get("content") or ""),
                                "free_pct_after": [s.free_pct for s in tail],
                                "rss_gib_after": max(((s.server_rss_gib or 0.0) for s in tail), default=None)}
            self.cool(10.0)
        return out

    def probe_decode(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"rounds": []}
        msgs = lambda i: [{"role": "user", "content": f"Story #{i}: write a long, detailed tale about a lighthouse."}]  # noqa
        for width in (1, 4):
            for rnd, lp in enumerate((False, True, False, True)):
                t0 = time.monotonic()
                res = self.parallel([dict(messages=msgs(j), max_tokens=384, ignore_eos=True, logprobs=lp,
                                          seed=100 + j) for j in range(width)])
                wall = time.monotonic() - t0
                gen = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in res)
                out["rounds"].append({"width": width, "logprobs": lp, "round": rnd, "wall_s": round(wall, 2),
                                      "completion_tokens": gen, "aggregate_tok_s": round(gen / wall, 2) if wall else None,
                                      "per_stream_tok_s": [(r.get("timings") or {}).get("predicted_per_second")
                                                           for r in res]})
                self.cool(8.0)
        for width in (1, 4):
            for lp in (False, True):
                vals = [r["aggregate_tok_s"] for r in out["rounds"] if r["width"] == width and r["logprobs"] == lp]
                out[f"w{width}_logprobs_{'on' if lp else 'off'}_mean_tok_s"] = round(sum(vals) / len(vals), 2)
        return out

    def _tool_loop(self, echo_reasoning: bool, id_slot: Optional[int], tag: str) -> Dict[str, Any]:
        tools = [{"type": "function", "function": {
            "name": "calculator", "description": "Evaluate one arithmetic expression on integers.",
            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                           "required": ["expression"]}}}]
        msgs: List[Dict[str, Any]] = [
            {"role": "system", "content": "You are a careful assistant. Use the calculator tool for every arithmetic "
                                          "step, exactly one tool call per turn."},
            {"role": "user", "content": "Using the calculator, one step per turn: (a) 48271 * 9311, (b) subtract 77 "
                                        "from that, (c) integer-divide the result by 13 using //. Then reply "
                                        "'FINAL: <number>'."}]
        turns = []
        for turn in range(7):
            r = self.chat(msgs, tools=tools, effort="high", max_tokens=3072, id_slot=id_slot,
                          raw_name=f"toolloop_{tag}_t{turn}" if turn < 2 else None)
            turns.append({"turn": turn, "prompt_tokens": prompt_tokens(r), "cached": cached_tokens(r),
                          "prompt_ms": (r.get("timings") or {}).get("prompt_ms"),
                          "tool_calls": len(r["tool_calls"]), "finish": r["finish_reason"],
                          "leaked_text_call": leaked_tool_text(r) and not r["tool_calls"],
                          "reasoning_chars": len(r["reasoning"]), "wall_s": r["wall_s"]})
            if not r["tool_calls"]:
                turns[-1]["final"] = r["content"][-120:]
                break
            assistant: Dict[str, Any] = {"role": "assistant", "content": r["content"],
                                         "tool_calls": [{"id": c["id"] or f"call_{turn}_{i}", "type": "function",
                                                         "function": {"name": c["name"], "arguments": c["arguments"]}}
                                                        for i, c in enumerate(r["tool_calls"])]}
            if echo_reasoning:
                assistant["reasoning_content"] = r["reasoning"]
            msgs.append(assistant)
            for i, c in enumerate(r["tool_calls"]):
                try:
                    args = json.loads(c["arguments"] or "{}")
                    result = safe_calc(args.get("expression")) if isinstance(args, dict) else "error: bad args"
                except ValueError:
                    result = "error: arguments were not valid JSON"
                msgs.append({"role": "tool", "tool_call_id": assistant["tool_calls"][i]["id"], "content": str(result)})
        hits = [t["cached"] / t["prompt_tokens"] for t in turns[1:] if t["cached"] is not None and t["prompt_tokens"]]
        return {"turns": turns, "mean_cache_hit_after_first": round(sum(hits) / len(hits), 3) if hits else None,
                "expected": (48271 * 9311 - 77) // 13}

    def probe_toolloop(self) -> Dict[str, Any]:
        out = {"echo_reasoning": self._tool_loop(True, 0, "echo")}
        self.cool()
        out["drop_reasoning"] = self._tool_loop(False, 0, "drop")
        return out

    def probe_format(self, n: int) -> Dict[str, Any]:
        spec = ("Write a complete JavaScript (ES2020, no imports) module of roughly 120-160 lines: "
                "(1) tokenize(src) supporting numbers, identifiers, the operators + - * / ( ), and string literals in "
                "single or double quotes with backslash escapes such as \\\" \\' \\\\ and \\n; "
                "(2) a regular-expression based whitespace skipper; (3) prettyPrint(tokens) built with template "
                "literals; (4) selfTest() asserting at least six cases, including strings that contain quotes and "
                "backslashes; end with module.exports = { tokenize, prettyPrint, selfTest };")
        variants = {
            "json_args": {
                "tools": [{"type": "function", "function": {
                    "name": "write_file", "description": "Create a file with the given full content.",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                    "content": {"type": "string"}},
                                   "required": ["path", "content"]}}}],
                "instruction": "Deliver the file by calling the write_file tool exactly once with path "
                               "\"tokenizer.js\" and the complete file as content. Do not paste the code in your reply."},
            "fenced_block": {
                "tools": [{"type": "function", "function": {
                    "name": "save_block", "description": "Save fenced code block number `block` of your reply.",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                    "block": {"type": "integer"}},
                                   "required": ["path", "block"]}}}],
                "instruction": "Write the complete file in your reply inside one ```javascript fenced code block, then "
                               "call the save_block tool exactly once with path \"tokenizer.js\" and block 1."},
        }
        out: Dict[str, Any] = {}
        for name, v in variants.items():
            rows = []
            for start in range(0, n, 4):
                jobs = [dict(messages=[{"role": "user", "content": spec + "\n\n" + v["instruction"]}], tools=v["tools"],
                             effort="high", max_tokens=6000, seed=200 + i, temperature=0.6,
                             raw_name=f"format_{name}_{i}" if i < 2 else None)
                        for i in range(start, min(n, start + 4))]
                for r in self.parallel(jobs):
                    row = {"finish": r["finish_reason"], "tool_calls": len(r["tool_calls"]),
                           "leaked_text_call": leaked_tool_text(r) and not r["tool_calls"],
                           "completion_tokens": (r.get("usage") or {}).get("completion_tokens"), "wall_s": r["wall_s"]}
                    code = None
                    if r["tool_calls"]:
                        try:
                            args = json.loads(r["tool_calls"][0]["arguments"])
                            row["args_json_ok"] = isinstance(args, dict)
                        except ValueError:
                            args, row["args_json_ok"] = None, False
                        if name == "json_args" and isinstance(args, dict):
                            code = args.get("content") if isinstance(args.get("content"), str) else None
                        elif name == "fenced_block" and isinstance(args, dict):
                            row["block_arg_ok"] = args.get("block") == 1
                    if name == "fenced_block":
                        code = first_js_block(r["content"])
                    row["code_chars"] = len(code) if code else 0
                    if code:
                        check = run_node_sandboxed(code, check_only=True, timeout_s=10.0)
                        row["node_check_ok"] = check.ok
                    else:
                        row["node_check_ok"] = False
                    row["delivered_ok"] = bool(r["tool_calls"]) and row.get("args_json_ok", False) and row["node_check_ok"]
                    rows.append(row)
                self.cool(8.0)
            out[name] = {"rows": rows, "delivered_ok": sum(r["delivered_ok"] for r in rows), "n": len(rows),
                         "tool_call_parsed": sum(r["tool_calls"] > 0 for r in rows),
                         "length_truncated": sum(r["finish"] == "length" for r in rows)}
        return out

    def probe_survival(self, n_slots: int) -> Dict[str, Any]:
        scenarios = []
        if n_slots == 4:
            scenarios = [("unpinned_main_plus_4", False, 4, 12000, 10000), ("pinned_main_plus_3", True, 3, 12000, 10000)]
        else:
            scenarios = [("pinned_main_plus_4", True, 4, 16000, 16000)]
        out = {}
        for name, pin, subs, main_tok, sub_tok in scenarios:
            main = [{"role": "system", "content": "You coordinate a team."},
                    {"role": "user", "content": filler(self.lines_for(main_tok), f"main-{name}", self.seed)
                     + "\n\nReply with one word."}]
            first = self.chat(main, max_tokens=8, temperature=0.0, id_slot=0 if pin else None)
            main = main + [{"role": "assistant", "content": first["content"]},
                           {"role": "user", "content": "Reply with one more word."}]
            t0 = time.monotonic()
            wave = self.parallel([dict(messages=[{"role": "user", "content": filler(self.lines_for(sub_tok),
                                                                                    f"sub{i}-{name}", self.seed)
                                                  + "\n\nContinue the list with new lines."}],
                                       max_tokens=384, ignore_eos=True, id_slot=(i + 1) if pin else None)
                                  for i in range(subs)])
            wave_s = time.monotonic() - t0
            self.pressure_check()
            again = self.chat(main, max_tokens=8, temperature=0.0, id_slot=0 if pin else None)
            gen = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in wave)
            out[name] = {"main_prompt_tokens": prompt_tokens(first),
                         "main_followup_prompt_tokens": prompt_tokens(again), "main_followup_cached": cached_tokens(again),
                         "main_followup_prompt_ms": (again.get("timings") or {}).get("prompt_ms"),
                         "sub_prompt_tokens": [prompt_tokens(r) for r in wave],
                         "sub_prefill_ms": [(r.get("timings") or {}).get("prompt_ms") for r in wave],
                         "wave_wall_s": round(wave_s, 2), "wave_aggregate_tok_s": round(gen / wave_s, 2) if wave_s else None}
            self.cool()
        return out

    def probe_slotsave(self) -> Dict[str, Any]:
        msgs = [{"role": "user", "content": filler(self.lines_for(8000), "save", self.seed) + "\n\nReply OK."}]
        self.chat(msgs, max_tokens=2, temperature=0.0, id_slot=0)
        out = {}
        for action in ("save", "restore"):
            t0 = time.monotonic()
            try:
                res = self.post(f"/slots/0?action={action}", {"filename": "phase0_slot0.bin"}, timeout=120)
                out[action] = {"ok": True, "wall_s": round(time.monotonic() - t0, 3),
                               "response": {k: res.get(k) for k in ("n_saved", "n_restored", "n_written", "n_read",
                                                                     "timings")} if isinstance(res, dict) else res}
            except urllib.error.HTTPError as exc:
                out[action] = {"ok": False, "status": exc.code, "body": exc.read()[:300].decode("utf-8", "replace")}
            except (OSError, ValueError) as exc:
                out[action] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        after = self.chat(msgs, max_tokens=2, temperature=0.0, id_slot=0)
        out["after_restore_cached"] = cached_tokens(after)
        out["after_restore_prompt_tokens"] = prompt_tokens(after)
        return out

    def probe_image(self) -> Dict[str, Any]:
        data = base64.b64encode(SCREENSHOT.read_bytes()).decode("ascii")
        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "Describe this webpage screenshot in two sentences, then list any visible defects "
                                     "(overlapping text, blank areas, clipped shapes)."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}]}]
        first = self.chat(msgs, max_tokens=300, temperature=0.0)
        second = self.chat(msgs, max_tokens=300, temperature=0.0)
        text_only = self.chat([{"role": "user", "content": msgs[0]["content"][0]["text"]}], max_tokens=4,
                              temperature=0.0)
        return {"image": SCREENSHOT.name, "prompt_tokens_with_image": prompt_tokens(first),
                "prompt_tokens_text_only": prompt_tokens(text_only), "prompt_ms": (first.get("timings") or {}).get("prompt_ms"),
                "repeat_cached": cached_tokens(second), "repeat_prompt_ms": (second.get("timings") or {}).get("prompt_ms"),
                "answer": first["content"][:800], "finish": first["finish_reason"]}

    def run(self, probes: List[str], profile: str, n_slots: int, format_n: int, save,
            result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Fill ``result`` in place (it is already part of the saved report) so every finished probe,
        including its error text, survives an interruption."""
        result = {} if result is None else result
        result["probes"] = {}
        try:
            for name in probes:
                t0 = time.monotonic()
                print(f"[{profile}] probe {name} ...", flush=True)
                try:
                    if name == "survival":
                        value = self.probe_survival(n_slots)
                    elif name == "format":
                        value = self.probe_format(format_n)
                    else:
                        value = getattr(self, f"probe_{name}")()
                except BenchStop:
                    raise
                except Exception as exc:  # one failed probe must not lose the others
                    value = {"error": f"{type(exc).__name__}: {exc}"}
                value["probe_wall_s"] = round(time.monotonic() - t0, 1)
                result["probes"][name] = value
                save()
                status = f"ERROR {value['error']}" if "error" in value else "ok"
                print(f"[{profile}] probe {name} done in {value['probe_wall_s']}s: {status[:300]}", flush=True)
                self.cool()
        except BenchStop as stop:
            result["stopped"] = str(stop)
            print(f"[{profile}] STOPPED: {stop}", flush=True)
        if self.monitor is not None:
            self.samples.extend(self.monitor.drain_samples())
        result["memory"] = summarize_samples(self.samples)
        return result


# ----------------------------------------------------------------------------------------------- main
def help_flags(binary: Path) -> Dict[str, Any]:
    try:
        res = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    text = res.stdout + res.stderr
    return {"returncode": res.returncode,
            "flags": {f: bool(re.search(r"(?<![\w-])" + re.escape(f) + r"(?![\w-])", text)) for f in HELP_FLAGS}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profiles", default="A,B,C")
    ap.add_argument("--probes", default="", help="comma list; default: each profile's own list")
    ap.add_argument("--format-n", type=int, default=8)
    ap.add_argument("--dry-run-url", default="", help="offline: run probes against a fake server, no model")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else ROOT / f"eval/results/phase0_harness_bench_{stamp}.json"
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    raw_dir = out_path.with_name(out_path.stem.replace("harness_bench", "raw") + "_raw")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    report: Dict[str, Any] = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "git_head": head,
                              "profiles": {}}

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out_path)

    chosen = [p.strip().upper() for p in args.profiles.split(",") if p.strip()]
    if args.dry_run_url:
        bench = Bench(args.dry_run_url, {}, raw_dir)
        bench.cool_scale = 0.0
        probes = [p for p in args.probes.split(",") if p] or PROFILE_PROBES["A"]
        report["profiles"]["dry"] = {}
        bench.run(probes, "dry", 4, args.format_n, save, report["profiles"]["dry"])
        save()
        print(f"WROTE {out_path}", flush=True)
        return 0

    from src.backend.server_manager import LLAMA_SERVER_BIN, IsolatedLlamaServer, LMStudioCoordinator
    from src.backend.watchdog import LiveResourceMonitor, SafetyWatchdog, capture_memory_snapshot

    report["help"] = help_flags(LLAMA_SERVER_BIN)
    report["preflight_memory"] = capture_memory_snapshot().to_dict()
    save()
    flags = (report["help"].get("flags") or {})
    with LMStudioCoordinator() as coord:
        for idx, name in enumerate(chosen):
            prof = PROFILES[name]
            probes = [p for p in args.probes.split(",") if p] or PROFILE_PROBES[name]
            if prof["vision"] is False:
                probes = [p for p in probes if p != "image"]
            if "slotsave" in probes and not flags.get("--slot-save-path"):
                probes = [p for p in probes if p != "slotsave"]
            extra = []
            if "slotsave" in probes:
                slot_dir = ROOT / "runtime_state" / "slots"
                slot_dir.mkdir(parents=True, exist_ok=True)
                extra = ["--slot-save-path", str(slot_dir)]
            entry: Dict[str, Any] = {"config": dict(prof, extra=extra), "probes_planned": probes}
            report["profiles"][name] = entry
            save()
            print(f"=== profile {name}: {prof} probes={probes}", flush=True)
            wd = SafetyWatchdog(min_free_pct=8, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)
            t_start = time.monotonic()
            with ExitStack() as stack:
                srv = stack.enter_context(IsolatedLlamaServer(
                    ctx_size=prof["ctx_size"], parallel=prof["parallel"], kv_type="q8_0",
                    vision_enabled=prof["vision"], cpu_ple=True, lazy_mode="on", kv_unified=True,
                    ctx_checkpoints=32, extra_args=extra, log_path=raw_dir / f"server_{name}.log",
                    watchdog=wd, gpu_lock=coord.gpu_lock))
                entry["startup_s"] = round(time.monotonic() - t_start, 1)
                mon = stack.enter_context(LiveResourceMonitor(wd, srv.proc.pid, interval_s=3.0))
                time.sleep(6.0)
                entry["idle_memory"] = summarize_samples(mon.drain_samples())
                bench = Bench(srv.base_url, srv.headers, raw_dir, monitor=mon)
                bench.run(probes, name, prof["parallel"], args.format_n, save, entry)
                save()
                hard = mon.abort_event.is_set()
            print(f"=== profile {name} finished; server stopped", flush=True)
            if hard or bench.soft_stopped:
                report["skipped_profiles"] = chosen[idx + 1:]
                save()
                break
            if idx + 1 < len(chosen):
                time.sleep(30.0)
    report["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    save()
    print(f"WROTE {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
