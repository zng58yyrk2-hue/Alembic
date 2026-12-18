"""A scripted, in-process stand-in for llama-server's HTTP API, for offline tests of the harness and benches.

It speaks the subset the project uses: streaming /v1/chat/completions (reasoning_content, content and
fragmented tool_calls deltas, usage + timings), /apply-template, /tokenize, /props, /slots, /health and
slot save/restore. Prompt caching is simulated per slot as the common prefix with the slot's previous
prompt + output, so cache-hit logic can be exercised. Behaviour is pluggable through ``respond``.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

FAKE_JS = r"""'use strict';
function tokenize(src) {
  const out = [];
  let i = 0;
  const ws = /\s/;
  while (i < src.length) {
    const c = src[i];
    if (ws.test(c)) { i++; continue; }
    if (c === '"' || c === "'") {
      let j = i + 1, s = '';
      while (j < src.length && src[j] !== c) {
        if (src[j] === '\\') { s += src[j + 1] === 'n' ? '\n' : src[j + 1]; j += 2; } else { s += src[j++]; }
      }
      out.push({ type: 'str', value: s }); i = j + 1; continue;
    }
    if (/[0-9]/.test(c)) { let j = i; while (j < src.length && /[0-9.]/.test(src[j])) j++;
      out.push({ type: 'num', value: Number(src.slice(i, j)) }); i = j; continue; }
    if (/[A-Za-z_]/.test(c)) { let j = i; while (j < src.length && /\w/.test(src[j])) j++;
      out.push({ type: 'id', value: src.slice(i, j) }); i = j; continue; }
    if ('+-*/()'.includes(c)) { out.push({ type: 'op', value: c }); i++; continue; }
    throw new Error(`bad char ${c}`);
  }
  return out;
}
function prettyPrint(tokens) { return tokens.map(t => `${t.type}:${JSON.stringify(t.value)}`).join(' '); }
function selfTest() {
  const t = tokenize('a + "q\\"x"');
  if (t.length !== 3 || t[2].value !== 'q"x') throw new Error('escape');
  return true;
}
module.exports = { tokenize, prettyPrint, selfTest };
"""


def render(
    messages: List[Dict[str, Any]],
    tools: Optional[list] = None,
    *,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
    add_generation_prompt: bool = True,
) -> str:
    """ChatML-like rendering that mirrors Qwen4's effort-in-system-line-1 and tool-block prefix."""
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    parts = []
    effort = (chat_template_kwargs or {}).get("reasoning_effort")
    if effort or tools:
        header = f"Reasoning effort is set to {effort}." if effort else ""
        if tools:
            header += ("\n\n" if header else "") + "# Tools\n" + json.dumps(tools, sort_keys=True)
        parts.append("<|im_start|>system\n" + header + "<|im_end|>\n")
    for i, m in enumerate(messages):
        content = m.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "<image>") if p.get("type") == "text" else "<image>" for p in content)
        body = content or ""
        if m.get("role") == "assistant":
            if i > last_user and m.get("reasoning_content"):
                body = "<think>\n" + m["reasoning_content"] + "\n</think>\n" + body
            for call in m.get("tool_calls") or []:
                body += "<tool_call>" + json.dumps(call.get("function", {}), sort_keys=True) + "</tool_call>"
        parts.append(f"<|im_start|>{m.get('role')}\n{body}<|im_end|>\n")
    return "".join(parts) + ("<|im_start|>assistant\n" if add_generation_prompt else "")


def template_problem(body: Dict[str, Any]) -> Optional[str]:
    """Mirror the real Qwen4 template's checks; llama-server's chat endpoint defaults enable_thinking=true."""
    kw = body.get("chat_template_kwargs") or {}
    effort, thinking = kw.get("reasoning_effort"), kw.get("enable_thinking", True)
    if effort is not None and effort not in ("xhigh", "high", "low", "off"):
        return f"Unexpected reasoning effort {effort}."
    if thinking and effort == "off":
        return "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."
    if thinking is False and effort not in (None, "off"):
        return f"Conflicting thinking settings: enable_thinking=false with reasoning_effort={effort}."
    return None


def default_respond(body: Dict[str, Any]) -> Dict[str, Any]:
    msgs = body.get("messages") or []
    tools = [t["function"]["name"] for t in body.get("tools") or []]
    effort = (body.get("chat_template_kwargs") or {}).get("reasoning_effort", "off")
    reasoning = "" if effort == "off" else "Let me think about this carefully."
    if "calculator" in tools:
        results = [m["content"] for m in msgs if m.get("role") == "tool"]
        steps = ["48271 * 9311", "{} - 77", "{} // 13"]
        if len(results) < len(steps):
            expr = steps[len(results)].format(*(results[-1:] or []))
            return {"reasoning": reasoning, "tool_calls": [("calculator", json.dumps({"expression": expr}))]}
        return {"reasoning": reasoning, "content": f"FINAL: {results[-1]}"}
    if "write_file" in tools:
        return {"reasoning": reasoning,
                "tool_calls": [("write_file", json.dumps({"path": "tokenizer.js", "content": FAKE_JS}))]}
    if "save_block" in tools:
        return {"reasoning": reasoning, "content": "Here it is.\n```javascript\n" + FAKE_JS + "```\n",
                "tool_calls": [("save_block", json.dumps({"path": "tokenizer.js", "block": 1}))]}
    if body.get("ignore_eos"):
        n = int(body.get("max_tokens") or 16)
        return {"reasoning": "", "content": "w " * n, "n_content": n, "finish": "length"}
    last = msgs[-1].get("content") if msgs else ""
    if isinstance(last, list):
        return {"reasoning": reasoning, "content": "A webpage screenshot with a bicycle; no defects."}
    return {"reasoning": reasoning, "content": "OK"}


def _chunks(text: str, size: int = 8):
    return [text[i:i + size] for i in range(0, len(text), size)]


class FakeLlamaServer:
    def __init__(self, *, n_slots: int = 4, api_key: Optional[str] = None,
                 respond: Callable[[Dict[str, Any]], Dict[str, Any]] = default_respond) -> None:
        self.n_slots, self.api_key, self.respond = n_slots, api_key, respond
        self.requests: List[Dict[str, Any]] = []
        self.slot_text: Dict[int, str] = {}
        self.lock = threading.Lock()
        self._next_slot = 0
        self.httpd: Optional[ThreadingHTTPServer] = None

    @property
    def base_url(self) -> str:
        host, port = self.httpd.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def __enter__(self) -> "FakeLlamaServer":
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _auth_ok(self):
                if fake.api_key and self.headers.get("Authorization") != f"Bearer {fake.api_key}":
                    self._json(401, {"error": "unauthorized"})
                    return False
                return True

            def _json(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if not self._auth_ok():
                    return
                path = urlsplit(self.path).path
                if path == "/health":
                    self._json(200, {"status": "ok"})
                elif path == "/props":
                    self._json(200, {"total_slots": fake.n_slots, "build_info": "fake",
                                     "chat_template": "{# fake #} reasoning_content tool_calls tools",
                                     "default_generation_settings": {"n_ctx": 16384},
                                     "modalities": {"vision": False}})
                elif path == "/slots":
                    self._json(200, [{"id": i, "n_ctx": 16384, "is_processing": False}
                                     for i in range(fake.n_slots)])
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self):
                if not self._auth_ok():
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                path = urlsplit(self.path).path
                with fake.lock:
                    fake.requests.append({"path": self.path, "body": body})
                if path == "/tokenize":
                    self._json(200, {"tokens": list(range(len(body.get("content", "")) // 4))})
                elif path == "/apply-template":
                    self._json(200, {"prompt": render(
                        body.get("messages") or [],
                        body.get("tools"),
                        chat_template_kwargs=body.get("chat_template_kwargs"),
                        add_generation_prompt=bool(body.get("add_generation_prompt", True)),
                    )})
                elif path == "/completion":
                    prompt = str(body.get("prompt") or "")
                    with fake.lock:
                        slot = body.get("id_slot")
                        if slot is None or slot < 0:
                            slot = fake._next_slot % fake.n_slots
                            fake._next_slot += 1
                        if body.get("cache_prompt", True):
                            fake.slot_text[slot] = prompt
                    self._json(200, {"content": "", "stop": True, "tokens_evaluated": len(prompt) // 4,
                                     "tokens_predicted": 0, "tokens_cached": 0})
                elif path.startswith("/slots/"):
                    self._json(200, {"n_saved": 10, "n_restored": 10, "timings": {"ms": 1.0}})
                elif path == "/v1/chat/completions":
                    problem = template_problem(body)
                    if problem:
                        self._json(500, {"error": {"code": 500, "message": problem, "type": "server_error"}})
                    else:
                        try:
                            self._chat(body)
                        except (BrokenPipeError, ConnectionResetError):
                            self.close_connection = True  # the client hung up on purpose (cap, cancel)
                else:
                    self._json(404, {"error": "not found"})

            def _send(self, obj):
                data = b"data: " + json.dumps(obj).encode() + b"\n\n"
                self.wfile.write(hex(len(data))[2:].encode() + b"\r\n" + data + b"\r\n")

            def _chat(self, body):
                prompt = render(
                    body.get("messages") or [],
                    body.get("tools"),
                    chat_template_kwargs=body.get("chat_template_kwargs"),
                )
                with fake.lock:
                    slot = body.get("id_slot")
                    if slot is None or slot < 0:
                        slot = fake._next_slot % fake.n_slots
                        fake._next_slot += 1
                    previous = fake.slot_text.get(slot, "")
                common = 0
                for a, b in zip(previous, prompt):
                    if a != b:
                        break
                    common += 1
                reply = fake.respond(body)
                if reply.get("delay"):
                    time.sleep(reply["delay"])
                calls = reply.get("tool_calls") or []
                content = reply.get("content") or ""
                reasoning = reply.get("reasoning") or ""
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                base = {"object": "chat.completion.chunk", "model": "fake"}
                for piece in _chunks(reasoning):
                    if reply.get("chunk_delay"):
                        time.sleep(reply["chunk_delay"])
                    self._send(dict(base, choices=[{"index": 0, "delta": {"reasoning_content": piece}}]))
                for piece in _chunks(content):
                    if reply.get("content_delay"):
                        time.sleep(reply["content_delay"])
                    self._send(dict(base, choices=[{"index": 0, "delta": {"content": piece}}]))
                for idx, (name, args) in enumerate(calls):
                    self._send(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [
                        {"index": idx, "id": f"call_{idx}", "type": "function",
                         "function": {"name": name, "arguments": ""}}]}}]))
                    for piece in _chunks(args, 10):
                        self._send(dict(base, choices=[{"index": 0, "delta": {"tool_calls": [
                            {"index": idx, "function": {"arguments": piece}}]}}]))
                finish = reply.get("finish") or ("tool_calls" if calls else "stop")
                self._send(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": finish}]))
                n_prompt = len(prompt) // 4
                n_cached = common // 4
                n_gen = reply.get("n_content") or (len(content) + len(reasoning)
                                                   + sum(len(a) for _, a in calls)) // 4
                self._send(dict(base, choices=[], usage={
                    "prompt_tokens": n_prompt, "completion_tokens": n_gen, "total_tokens": n_prompt + n_gen,
                    "prompt_tokens_details": {"cached_tokens": n_cached}},
                    timings={"cache_n": n_cached, "prompt_n": n_prompt - n_cached, "prompt_ms": 1.0,
                             "prompt_per_second": 1000.0, "predicted_n": n_gen, "predicted_per_second": 50.0}))
                self.wfile.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")
                with fake.lock:
                    fake.slot_text[slot] = prompt + reasoning + content

        class QuietServer(ThreadingHTTPServer):
            def handle_error(self, request, client_address):  # clients hang up on purpose (caps, cancels)
                pass

        self.httpd = QuietServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
