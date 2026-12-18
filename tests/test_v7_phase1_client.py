"""Phase 1-1: tool calling in DeepConfClient, with pre-V7 request bodies left byte-identical."""
import io
import json
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import deepconf  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer, default_respond  # noqa: E402

CALC = [{"type": "function", "function": {"name": "calculator", "description": "arith",
                                          "parameters": {"type": "object",
                                                         "properties": {"expression": {"type": "string"}}}}}]
USER = [{"role": "user", "content": "compute"}]
PRE_V7_KEYS = {"messages", "chat_template_kwargs", "temperature", "top_p", "top_k", "min_p", "presence_penalty",
               "repeat_penalty", "seed", "max_tokens", "stream", "stream_options", "logprobs", "top_logprobs",
               "cache_prompt"}


def run(respond=default_respond, *, native_text_reasoning=False, **kwargs):
    with FakeLlamaServer(respond=respond) as fake:
        client = deepconf.DeepConfClient(fake.base_url, fake.headers, native_text_reasoning=native_text_reasoning)
        tr = client.generate_trajectory(kwargs.pop("messages", USER), timeout=30, **kwargs)
        return tr, [r for r in fake.requests if r["path"].startswith("/v1/chat")], fake.requests


class BackwardCompatibilityTests(unittest.TestCase):
    def test_default_request_body_is_exactly_the_pre_v7_body(self):
        tr, chats, _ = run(reasoning_effort="high", max_tokens=64, seed=3)
        body = chats[0]["body"]
        self.assertEqual(set(body), PRE_V7_KEYS)
        self.assertEqual((body["logprobs"], body["top_logprobs"], body["max_tokens"]), (True, 20, 64))
        self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "high"})
        self.assertEqual(tr.tool_calls, [])
        self.assertNotIn("tool_calls", tr.to_summary())

    def test_plain_text_reasoning_budget_is_opt_in_and_finishes_in_one_stream(self):
        for native, effort in ((False, "high"), (True, "off"), (True, "high")):
            with self.subTest(native=native, effort=effort):
                use_native = native and effort == "high"
                # The native response reaches the client cap before switching to the answer.
                reasoning = "working " * 32 if use_native else "brief"
                tr, chats, requests = run(lambda _: {"reasoning": reasoning, "content": "42"},
                                          native_text_reasoning=native, reasoning_effort=effort,
                                          reasoning_cap=32, max_tokens=256)
                self.assertEqual(len(requests), 1)
                self.assertEqual(chats[0]["body"].get("reasoning_budget_tokens"), 32 if use_native else None)
                self.assertEqual(chats[0]["body"]["max_tokens"], 256)
                self.assertEqual(tr.content, "42")
                self.assertFalse(tr.forced_think_close)

    def test_native_text_does_not_send_a_continuation_after_the_budget_is_spent(self):
        tr, _, requests = run(lambda _: {"reasoning": "working", "finish": "length", "n_content": 64},
                              native_text_reasoning=True, reasoning_cap=32, max_tokens=64)
        self.assertEqual(len(requests), 1)
        self.assertEqual(tr.finish_reason, "forced_close_length")
        self.assertEqual(tr.budget_charge_tokens, 64)

    def test_native_text_keeps_the_fallback_when_the_server_stops_in_thinking(self):
        requests = []

        @contextmanager
        def respond(path, payload, *_):
            requests.append((path, payload))
            if path == "/apply-template":
                yield io.BytesIO(b'{"prompt":"rendered"}')
                return
            if path == "/v1/chat/completions":
                events = [{"choices": [{"delta": {"reasoning_content": "Almost there"}}]},
                          {"choices": [{"finish_reason": "stop"}], "usage": {"completion_tokens": 30}}]
            else:
                events = [{"content": "42", "stop": True, "tokens_predicted": 2}]
            stream = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
            yield io.BytesIO(stream + b"data: [DONE]\n\n")

        client = deepconf.DeepConfClient("http://127.0.0.1:9", {}, native_text_reasoning=True)
        client._response = respond
        result = client.generate_trajectory(USER, reasoning_cap=32, max_tokens=64, answer_budget_on_force=32)
        self.assertEqual([path for path, _ in requests], ["/v1/chat/completions", "/apply-template", "/completion"])
        self.assertEqual(result.content, "42")
        self.assertEqual(result.budget_charge_tokens, 32)

    def test_option_validation(self):
        client = deepconf.DeepConfClient("http://127.0.0.1:9", {})
        for bad in ({"tools": []}, {"tools": "x"}, {"id_slot": -1}, {"id_slot": True}, {"reasoning_effort": "medium"}):
            with self.assertRaises(ValueError, msg=bad):
                client.generate_trajectory(USER, timeout=1, **bad)


class ToolCallTests(unittest.TestCase):
    def test_fragmented_tool_call_is_assembled(self):
        tr, chats, _ = run(tools=CALC, tool_choice="auto", reasoning_effort="high", max_tokens=256,
                           logprobs=False, id_slot=2)
        body = chats[0]["body"]
        self.assertEqual(body["tools"], CALC)
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual(body["id_slot"], 2)
        self.assertNotIn("logprobs", body)
        self.assertNotIn("top_logprobs", body)
        self.assertIsNone(tr.infra_error)
        self.assertEqual(tr.finish_reason, "tool_calls")
        self.assertEqual(tr.tool_calls, [{"id": "call_0", "type": "function", "function": {
            "name": "calculator", "arguments": json.dumps({"expression": "48271 * 9311"})}}])
        self.assertEqual(tr.to_summary()["tool_calls"], 1)

    def test_cap_does_not_fire_once_a_call_has_started(self):
        def respond(body):
            return {"reasoning": "short", "tool_calls": [("calculator", json.dumps({"expression": "1+" * 200 + "1"}))]}
        tr, chats, _ = run(respond, tools=CALC, reasoning_effort="high", reasoning_cap=3, max_tokens=4096)
        self.assertEqual(len(chats), 1, "no forced continuation after the model already acted")
        self.assertFalse(tr.forced_think_close)
        self.assertEqual(json.loads(tr.tool_calls[0]["function"]["arguments"])["expression"], "1+" * 200 + "1")

    def test_forced_close_continues_on_chat_endpoint_with_tools_and_thinking(self):
        def respond(body):
            if (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False:
                return {"tool_calls": [("calculator", json.dumps({"expression": "2*3"}))]}
            return {"reasoning": "hmm " * 400, "content": ""}
        tr, chats, everything = run(respond, tools=CALC, reasoning_effort="xhigh", reasoning_cap=20,
                                    answer_budget_on_force=512, max_tokens=4096, id_slot=2)
        self.assertEqual(len(chats), 2)
        self.assertFalse(any(r["path"] in ("/apply-template", "/completion") for r in everything))
        first, cont = chats[0]["body"], chats[1]["body"]
        self.assertEqual(first["max_tokens"], 4096 - 512, "answer room is reserved up front")
        self.assertEqual(first["id_slot"], 2)
        self.assertNotIn("id_slot", cont)
        self.assertEqual(cont["tools"], CALC)
        self.assertEqual(cont["chat_template_kwargs"], {"reasoning_effort": "off", "enable_thinking": False})
        self.assertLessEqual(cont["max_tokens"], 512)
        self.assertEqual(cont["messages"][:-2], USER)
        self.assertEqual(cont["messages"][-2]["role"], "assistant")
        self.assertTrue(cont["messages"][-2]["reasoning_content"].startswith("hmm"))
        self.assertIn("Thinking budget reached", cont["messages"][-1]["content"])
        self.assertTrue(tr.forced_think_close)
        self.assertEqual(tr.tool_calls[0]["function"]["arguments"], json.dumps({"expression": "2*3"}))
        self.assertLessEqual(tr.budget_charge_tokens, 4096)

    def test_native_reasoning_budget_sent_for_tools_and_finishes_in_one_call(self):
        def respond(body):
            self.assertEqual(body.get("reasoning_budget_tokens"), 64)
            return {"reasoning": "think " * 30, "tool_calls": [("calculator", json.dumps({"expression": "6*7"}))]}

        tr, chats, _ = run(respond, tools=CALC, reasoning_effort="xhigh", reasoning_cap=64,
                           answer_budget_on_force=512, max_tokens=4096, id_slot=1)
        self.assertEqual(len(chats), 1)
        self.assertFalse(tr.forced_think_close)
        self.assertEqual(chats[0]["body"]["id_slot"], 1)
        self.assertEqual(json.loads(tr.tool_calls[0]["function"]["arguments"])["expression"], "6*7")

    def test_malformed_tool_call_delta_is_a_transport_error(self):
        def respond(body):
            return {"content": "x"}
        with FakeLlamaServer(respond=respond) as fake:
            original = fake.respond
            client = deepconf.DeepConfClient(fake.base_url, {})
            calls = {}
            with self.assertRaises(ValueError):
                deepconf.merge_tool_call_deltas(calls, [{"index": 0, "function": {"arguments": 5}}])
            with self.assertRaises(ValueError):
                deepconf.merge_tool_call_deltas(calls, "nope")
            self.assertIs(fake.respond, original)
            tr = client.generate_trajectory(USER, tools=CALC, timeout=30, max_tokens=64)
            self.assertEqual(tr.content, "x")


if __name__ == "__main__":
    unittest.main()
