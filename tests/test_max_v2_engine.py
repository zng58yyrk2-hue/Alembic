"""Offline protocol and pipeline regressions. Run with python3 tests/test_max_v2_engine.py."""
import contextlib
import http.client
import io
import json
import socket
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.deepconf import DeepConfClient, TrajectoryResult
from src.core import max_engine as engine
from src.verifiers.sandbox import SandboxResult


def sse(event):
    return b"data: " + json.dumps(event).encode() + b"\n\n"


def delta(**fields):
    return sse({"choices": [{"delta": fields}]})


class HTTPPeer:
    """Run real HTTP/1.1 bytes over socket pairs. No ports, DNS, GPU, or external processes."""

    def __init__(self, handle):
        self.handle = handle
        self.pool = ThreadPoolExecutor(max_workers=4)
        self.paths = []
        self.work = []

    def __enter__(self):
        def connect(conn):
            conn.sock, server = socket.socketpair()
            self.work.append(self.pool.submit(self.serve, server))
        self.patch = patch.object(http.client.HTTPConnection, "connect", connect)
        self.patch.start()
        return self

    def serve(self, peer):
        with peer, peer.makefile("rb") as reader:
            peer.settimeout(2)
            _, path, _ = reader.readline().decode().split()
            headers = http.client.parse_headers(reader)
            body = json.loads(reader.read(int(headers["Content-Length"])))
            self.paths.append(path)
            self.handle(path, body, peer)

    def __exit__(self, *exc):
        self.patch.stop()
        self.pool.shutdown()
        for work in self.work:
            work.result()


HEAD = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"
DONE = b"data: [DONE]\n\n"


class TransportTests(unittest.TestCase):
    def test_stalled_requests_disconnect_and_classify(self):
        for phase in ("/v1/chat/completions", "/completion", "/apply-template"):
            for stop in ("sibling_early_exit", "watchdog_live_abort", "deadline_exceeded"):
                with self.subTest(phase=phase, stop=stop):
                    watchdog, cancel, disconnected = (threading.Event() for _ in range(3))
                    def serve(path, body, sock):
                        if path == phase:
                            # Partial body line/chunk, or a partial HTTP header for apply-template.
                            sock.sendall(b"HTTP/1.1 200 " if path == "/apply-template" else HEAD + b"data: {")
                            time.sleep(.09)  # Exercise multiple real read timeouts before setting the event.
                            if stop == "sibling_early_exit":
                                cancel.set()
                            elif stop == "watchdog_live_abort":
                                watchdog.set()
                            self.assertEqual(sock.recv(1), b"")
                            disconnected.set()
                        elif path == "/apply-template":
                            sock.sendall(HEAD + b'{"prompt":"PREFIX"}')
                        else:
                            sock.sendall(HEAD + delta(reasoning_content="start"))
                        if path == "/completion":
                            self.assertTrue(body["stream"])
                            self.assertIn("</think>", body["prompt"])
                    start = time.monotonic()
                    with HTTPPeer(serve):
                        result = DeepConfClient("http://local", {}, watchdog).generate_trajectory(
                            [], reasoning_cap=1, socket_read_timeout_s=.04, cancel_event=cancel,
                            deadline_monotonic=start + (.14 if stop == "deadline_exceeded" else 1))
                    self.assertLess(time.monotonic()-start, .7)
                    self.assertTrue(disconnected.is_set())
                    self.assertTrue(result.aborted and result.pruned_early)
                    self.assertEqual(result.abort_reason, stop)
                    self.assertEqual(result.infra_error is None, stop == "sibling_early_exit")
                    self.assertEqual(result.to_summary()["abort_reason"], stop)

    def test_partial_chunk_survives_repeated_timeouts(self):
        payload = delta(content="hello") + sse({"choices": [{"finish_reason": "stop"}]}) + DONE
        def serve(path, body, sock):
            sock.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            # Pauses inside both a chunk-size line and the SSE record.
            header = f"{len(payload):x}".encode()
            sock.sendall(header[:1])
            time.sleep(.07)
            sock.sendall(header[1:] + b"\r\n" + payload[:14])
            time.sleep(.07)
            sock.sendall(payload[14:] + b"\r\n0\r\n\r\n")
        updates = []
        with HTTPPeer(serve):
            tr = DeepConfClient("http://local", {}).generate_trajectory(
                [], socket_read_timeout_s=.025, progress_cb=updates.append)
        self.assertEqual((tr.content, tr.finish_reason, tr.infra_error), ("hello", "stop", None))
        self.assertEqual(updates[-1]["content_tokens"], 1)

    def test_unreported_usage_conservatively_charges_the_request(self):
        for usage, charge in [(b"", 20), (sse({"usage": {"completion_tokens": 4}}), 4)]:
            with HTTPPeer(lambda path, body, sock: sock.sendall(HEAD + delta(content="Hello") + usage + DONE)):
                r = DeepConfClient("http://local", {}).generate_trajectory([], max_tokens=20)
            self.assertEqual(r.budget_charge_tokens, charge)
            self.assertEqual(r.total_gen_tokens, 1 if not usage else 4)

    def test_parallel_external_and_global_cancellation(self):
        for watchdog in (False, True):
            signal = threading.Event()
            ready = threading.Barrier(2)
            def serve(path, body, sock):
                sock.sendall(HEAD + b"data: ")
                ready.wait(1)
                signal.set()
                self.assertEqual(sock.recv(1), b"")
            client = DeepConfClient("http://local", {}, signal if watchdog else None)
            specs = [{"messages": [], "kwargs": {"socket_read_timeout_s": .05}} for _ in range(2)]
            with HTTPPeer(serve):
                rs = client.generate_parallel(specs, cancel_event=None if watchdog else signal)
            for tr in rs:
                self.assertEqual(tr.abort_reason, "watchdog_live_abort" if watchdog else "sibling_early_exit")
                self.assertEqual(bool(tr.infra_error), watchdog)

    def test_forced_continuation_usage_and_progress(self):
        def serve(path, body, sock):
            if path.endswith("completions"):
                data = delta(reasoning_content="think")
            elif path == "/apply-template":
                data = b'{"prompt":"template"}'
            else:
                data = sse({"content":"42"}) + sse({"stop":True, "tokens_predicted":2, "tokens_cached":7})
            sock.sendall(HEAD + data)
        updates = []
        with HTTPPeer(serve):
            tr = DeepConfClient("http://local", {}).generate_trajectory([], reasoning_cap=1, progress_cb=updates.append)
        self.assertEqual((tr.content, tr.total_gen_tokens, tr.cont_cached_tokens), ("42", 3, 7))
        self.assertEqual([e["phase"] for e in updates], ["chat", "continuation"])
        self.assertFalse(tr.aborted)

    def test_http_errors_malformed_and_truncated_stream(self):
        for data in (b"HTTP/1.1 503 Down\r\n\r\n", HEAD+b"data: broken\n", HEAD+delta(content="partial")):
            with self.subTest(data=data), HTTPPeer(lambda path, body, sock: sock.sendall(data)):
                tr = DeepConfClient("http://local", {}).generate_trajectory([])
                self.assertTrue(tr.aborted and tr.infra_error)
        with patch.object(http.client.HTTPConnection, "connect", side_effect=ConnectionRefusedError("offline")):
            tr = DeepConfClient("http://local", {}).generate_trajectory([])
        self.assertIn("offline", tr.infra_error)

    def test_race_disconnects_slower_sibling(self):
        slow_started, disconnected = threading.Event(), threading.Event()
        def serve(path, body, sock):
            if body["seed"] == 1:
                self.assertTrue(slow_started.wait(1))
                sock.sendall(HEAD + delta(content="winner") + DONE)
            else:
                sock.sendall(HEAD + b"data: ")
                slow_started.set()
                self.assertEqual(sock.recv(1), b"")
                disconnected.set()
        specs = [{"messages": [], "kwargs": {"seed": i, "socket_read_timeout_s": .05}} for i in (2, 1)]
        seen = []
        def early(i, tr, results):
            seen.append((i, results[0], tr.content))
            return True
        with HTTPPeer(serve):
            a, b = DeepConfClient("http://local", {}).generate_parallel_race(specs, early_stop_fn=early)
        self.assertEqual(seen, [(1, None, "winner")])
        self.assertTrue(disconnected.is_set())
        self.assertEqual((a.abort_reason, a.infra_error, b.content), ("sibling_early_exit", None, "winner"))


def trajectory(branch, body, conf=1., **kwargs):
    return TrajectoryResult(branch, body, "private reasoning", 0, 0, 0, 0, 1, 1,
                            "stop", conf, conf, conf, -1, **kwargs)


class MockClient:
    def __init__(self, replies):
        self.replies = replies
        self.calls = {}
        self.messages = {}
        self.batches = []
        self.worker_limits = []
        self.global_abort = threading.Event()

    def generate_trajectory(self, messages, *, branch_id, **kwargs):
        self.messages[branch_id] = messages
        self.calls[branch_id] = ("\n".join(m["content"] for m in messages), kwargs)
        reply = self.replies[branch_id]
        if isinstance(reply, TrajectoryResult):
            return reply
        body, conf = reply if isinstance(reply, tuple) else (reply, 1)
        return trajectory(branch_id, body, conf)

    def batch(self, race, specs, **kwargs):
        self.worker_limits.append(kwargs["max_workers"])
        self.batches.append((race, [s["kwargs"]["branch_id"] for s in specs]))
        return [self.generate_trajectory(s["messages"], **s["kwargs"],
                    cancel_event=kwargs["cancel_event"], deadline_monotonic=kwargs["deadline_monotonic"]) for s in specs]

    def generate_parallel(self, specs, **kwargs):
        return self.batch(False, specs, **kwargs)

    def generate_parallel_race(self, specs, **kwargs):
        return self.batch(True, specs, **kwargs)


def py(code):
    return f"```python\n{code}\n```"


def local_sandbox(code, **kwargs):
    """Execute only the fixed benign fixtures below in an isolated test namespace."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        try:
            exec(code, {"__name__": "__main__"})
        except Exception as exc:
            return SandboxResult(False, 1, output.getvalue(), repr(exc))
    return SandboxResult(True, 0, output.getvalue(), "")


class EngineTests(unittest.TestCase):
    def solve(self, route, replies, prompt="task", mode="max_v2", **kwargs):
        self.client = MockClient(replies)
        with patch.object(engine, "run_python_sandboxed", side_effect=local_sandbox) as self.sandbox:
            return engine.Qwen4MaxEngine(self.client).solve(prompt, mode=mode, route_override=route, **kwargs)

    def test_exact_marker_and_head_tail(self):
        for bad in ("trailing answer\n42", "VERIFIED_RESULT:\n42", "xVERIFIED_RESULT: 42",
                    "VERIFIED_RESULT: 1\nVERIFIED_RESULT: 2"):
            self.assertIsNone(engine.extract_verified_result(bad))
        self.assertEqual(engine.extract_verified_result("log\nVERIFIED_RESULT: 42\nnoise"), "42")
        long = "BACKGROUND"+"_"*20000+"TAIL FORMAT"
        trimmed = engine.preserve_head_tail(long, 48)
        self.assertTrue(trimmed.startswith("BACKGROUND") and trimmed.endswith("TAIL FORMAT"))
        self.assertEqual(len(trimmed), 48)
        self.assertEqual(engine.preserve_head_tail(long, 0), "")

    def test_v1_repaired_script_reaches_judge(self):
        replies = {"max_ml_b0_analytic": "FINAL_ANSWER: 2", "max_ml_b1_alt": "FINAL_ANSWER: 4",
                   "max_ml_b2_codeverify": py("raise ValueError('OLD')"),
                   "max_ml_pyfix": py("print('VERIFIED_RESULT: 3') # REPAIRED"), "max_ml_rsa_synth": "final"}
        r = self.solve("math_logic", replies, mode="max_v1")
        judge = self.client.calls["max_ml_rsa_synth"][0]
        self.assertIn("# REPAIRED", judge)
        self.assertNotIn("OLD", judge)
        self.assertEqual((r.content, r.tool_calls), ("final", 2))

    def test_dual_consensus_and_formatter_correction(self):
        replies = {"v2_math_fast_0": py("assert sum([1]) == 1\nprint('VERIFIED_RESULT:', sum([1, 2]))"),
                   "v2_math_fast_1": py("assert 2*1 == 2\nprint('VERIFIED_RESULT:', 6//2)"),
                   "v2_math_format": "FINAL_ANSWER: 300"}
        r = self.solve("math_logic", replies, "compute; end with FINAL_ANSWER:", deadline_s=3)
        self.assertEqual((r.content, r.early_exit_reason), ("FINAL_ANSWER: 3", "dual_code_consensus"))
        self.assertEqual(set(self.client.calls), set(replies))
        self.assertEqual(len(self.client.batches), 1)
        self.assertEqual(len({kw["deadline_monotonic"] for _, kw in self.client.calls.values()}), 1)
        self.assertTrue(all(0 < call.kwargs["timeout_s"] <= 3 for call in self.sandbox.call_args_list))

    def test_conflict_runs_race_and_uses_repaired_evidence(self):
        replies = {"v2_math_fast_0": py("raise ValueError('ORIGINAL')"),
                   "v2_math_fix_0": py("assert 1\nprint('VERIFIED_RESULT: 2') # CORRECTED"),
                   "v2_math_fast_1": py("assert 2\nprint('VERIFIED_RESULT: 3')"),
                   "v2_math_tiebreak": "cannot resolve without full proof",
                   "v2_math_analysis_0": "proof A", "v2_math_analysis_1": "proof B", "v2_math_judge": "final"}
        r = self.solve("math_logic", replies)
        text, kw = self.client.calls["v2_math_judge"]
        self.assertEqual(self.client.batches[-1], (True, ["v2_math_analysis_0", "v2_math_analysis_1"]))
        for item in ("CORRECTED", "VERIFIED_RESULT: 2", "VERIFIED_RESULT: 3", "proof A", "proof B"):
            self.assertIn(item, text)
        self.assertNotIn("ORIGINAL", text)
        self.assertGreaterEqual(kw["answer_budget_on_force"], 2560)
        self.assertEqual((r.tool_calls, r.early_exit_reason, r.content), (3, None, "final"))

    def test_tiebreak_code_consensus_resolves_disagreement(self):
        replies = {
            "v2_math_fast_0": py("assert 1 + 1 == 2\nprint('VERIFIED_RESULT: 39')"),
            "v2_math_fast_1": py("assert 2 + 2 == 4\nprint('VERIFIED_RESULT: 326')"),
            "v2_math_tiebreak": py("assert 3 + 3 == 6\nprint('VERIFIED_RESULT: 39')"),
            "v2_math_format": "Concise verified proof.\nFINAL_ANSWER: 39",
        }
        r = self.solve("math_logic", replies, "Compute exact value. End with FINAL_ANSWER:")
        self.assertEqual((r.tool_calls, r.early_exit_reason), (3, "tiebreak_code_consensus"))
        self.assertNotIn("v2_math_analysis_0", self.client.calls)
        self.assertTrue(r.content.endswith("FINAL_ANSWER: 39"))

    def test_long_document_failure_and_conflict_require_reconciliation(self):
        prompt = "HEAD"+"x"*16000+"TAIL FORMAT"
        for mode in ("max_v1", "max_v2"):
            for script in ("raise ValueError()", "print('VERIFIED_RESULT: 4')"):
                with self.subTest(mode=mode, script=script):
                    replies = {"max_long_b0_extract": py(script)+"\nFINAL_ANSWER: 3",
                               "max_long_b1_reverse": py("print('VERIFIED_RESULT: 3')")+"\nFINAL_ANSWER: 3",
                               "max_long_reconcile": "resolved"}
                    if mode == "max_v2":
                        replies["v2_long_recompute"] = py("print('VERIFIED_RESULT: 3')")
                    r = self.solve("math_logic", replies, prompt, mode)
                    self.assertIsNone(r.early_exit_reason)
                    self.assertEqual(r.content, "resolved")
                    self.assertIn("TAIL FORMAT", self.client.calls["max_long_reconcile"][0])
                    self.assertEqual(r.tool_calls, 3 if mode == "max_v2" else 2)

    def test_long_document_verified_consensus(self):
        reading = py("print('VERIFIED_RESULT: 3')")+"\nFINAL_ANSWER: 3"
        r = self.solve("math_logic", {"max_long_b0_extract": reading, "max_long_b1_reverse": reading}, "x"*6001)
        self.assertEqual((r.tool_calls, r.early_exit_reason), (2, "long_doc_verified_consensus"))

    def test_tools_missing_suite_only_checks_import(self):
        code = py("if __name__ == '__main__':\n    raise RuntimeError('not an import')")
        r = self.solve("coding", {"xht_initial": code, "tool_code_selftest": "no script"},
                       mode="xhigh_plus_tools", max_tokens_cap=10)
        self.assertEqual((r.tool_calls, r.content), (1, code))
        self.assertNotIn("SELF_TESTS_OK", self.sandbox.call_args.args[0])
        self.assertEqual(self.client.calls["xht_initial"][1]["max_tokens"], 8)
        helper = self.client.calls["tool_code_selftest"][1]
        self.assertLessEqual(helper["max_tokens"], 4)
        self.assertLessEqual(helper["reasoning_cap"] + helper["answer_budget_on_force"], 4)

    def test_controlled_scores_ignore_stdout_and_require_strict_superset(self):
        base = py("print('PASSED 99/99')\ndef test_a(): assert 'a' in names\n"
                  "def test_b(): assert 'b' in names\ndef test_c(): assert 'c' in names\n"
                  "def test_d(): assert 'd' in names")
        def candidate(names):
            return py(f"print('PASSED 99/99')\nnames = {names!r}")
        for revised, final in [("ab", "ab"), ("acd", "ab"), ("abc", "abc")]:
            with self.subTest(revised=revised):
                start = candidate("ab")
                # Distinguish an equal-scoring rewrite from the original code.
                repair = py("names = "+repr(revised))
                replies = {"max_code_b0_clean": start, "max_code_b1_edge": candidate("a"),
                           "max_code_b2_algo": candidate("b"), "max_code_sstar_tests": base,
                           "max_code_repair_1": repair, "max_code_repair_2": "no code"}
                r = self.solve("coding", replies)
                self.assertEqual(r.content, repair if final == "abc" else start)
                self.assertNotIn("v2_code_distinguish", self.client.calls)
                self.assertEqual(r.tool_calls, 4)

    def test_distinguishing_suite_and_repair_rerun_union(self):
        a, b = py("def f(x): return 1"), py("def f(x): return int(x >= 0)")
        base = py("def test_base(): assert f(0) == 1")
        extra = py("def test_base(): assert f(-1) == 0\ndef test_two(): assert f(2) == 2")
        fixed = py("def f(x): return max(0, x) or int(x == 0)")
        replies = {"max_code_b0_clean": (a, 9), "max_code_b1_edge": b, "max_code_b2_algo": py("broken"),
                   "max_code_sstar_tests": base, "v2_code_distinguish": extra, "max_code_repair_1": fixed}
        r = self.solve("coding", replies)
        self.assertEqual(r.content, fixed)
        self.assertEqual(r.tool_calls, 7)
        self.assertNotIn("def f(", self.client.calls["max_code_sstar_tests"][0])
        self.assertNotIn("broken", self.client.calls["v2_code_distinguish"][0])
        self.assertIn("int(x >= 0)", self.client.calls["max_code_repair_1"][0])

    def test_vote_weighted_canonical_json_and_budget(self):
        replies = {"vote_0": ('FINAL_JSON: {"a":1,"b":0}', 3), "vote_1": ('```json\n{"b":0,"a":1.0}\n```', 3),
                   "vote_2": ("FINAL_ANSWER: 7", 5)}
        r = self.solve("math_logic", replies, mode="xhigh_vote_matched", max_tokens_cap=10)
        self.assertIn('"a":1', r.content)
        kws = [kw for _, kw in self.client.calls.values()]
        self.assertEqual([kw["max_tokens"] for kw in kws], [4, 3, 3])
        self.assertEqual(len(set(kw["seed"] for kw in kws)), 3)
        replies["vote_2"] = ("FINAL_ANSWER: 7", 8)
        self.assertEqual(self.solve("math_logic", replies, mode="xhigh_vote_matched").content, "FINAL_ANSWER: 7")

    def test_open_vote_prefers_complete_markup(self):
        incomplete = trajectory("vote_0", "<html><svg>", 10)
        complete = trajectory("vote_1", "<html><svg></svg></html>", 3)
        r = self.solve("html_svg", {"vote_0": incomplete, "vote_1": complete},
                       mode="xhigh_vote_matched", vote_k=2)
        self.assertEqual(r.content, complete.content)

    def test_no_suite_when_budget_exhausted_still_checks_import(self):
        r = self.solve("coding", {"xht_initial": py("value = 1")}, mode="xhigh_plus_tools", max_tokens_cap=1)
        self.assertEqual((r.tool_calls, r.total_gen_tokens), (1, 1))

    def test_print_only_suite_is_import_check_only(self):
        replies = {"xht_initial": py("x = 1"),
                   "tool_code_selftest": py("def test_01(): print('PASSED 99/99')")}
        self.solve("coding", replies, mode="xhigh_plus_tools")
        self.assertNotIn("PASSED 99/99", self.sandbox.call_args.args[0])

    def test_identical_fast_programs_require_independent_review(self):
        code = py("assert 1\nprint('VERIFIED_RESULT: 2')")
        replies = {"v2_math_fast_0": code, "v2_math_fast_1": code, "v2_math_tiebreak": code,
                   "v2_math_analysis_0": "A", "v2_math_analysis_1": "B", "v2_math_judge": "J"}
        r = self.solve("math_logic", replies)
        self.assertEqual((r.content, r.early_exit_reason), ("J", None))

    def test_real_entrypoint_routes_plain_python_spec(self):
        code = py("def f(): return 0")
        client = MockClient({"max_code_b0_clean": code, "max_code_b1_edge": code, "max_code_b2_algo": code,
                             "max_code_sstar_tests": py("def test_f(): assert f() == 0")})
        with patch.object(engine, "run_python_sandboxed", side_effect=local_sandbox):
            r = engine.Qwen4MaxEngine(client).solve("Write a Python function f returning zero.", mode="max_v2")
        self.assertEqual((r.route, r.content, r.tool_calls), ("coding", code, 3))
        self.assertNotIn("v2_code_distinguish", client.calls)

    def test_watchdog_interrupt_during_sandbox_stops_later_stages(self):
        code = py("assert 1\nprint('VERIFIED_RESULT: 1')")
        client = MockClient({"v2_math_fast_0": code, "v2_math_fast_1": code})
        def sandbox(script, *, timeout_s, cancel_event):
            client.global_abort.set()
            self.assertTrue(cancel_event.is_set())
            return SandboxResult(False, -1, "", "cancelled")
        with patch.object(engine, "run_python_sandboxed", side_effect=sandbox):
            r = engine.Qwen4MaxEngine(client).solve("FINAL_ANSWER:", mode="max_v2")
        self.assertEqual((r.abort_reason, r.infra_failed, r.tool_calls), ("watchdog_live_abort", True, 1))

    def test_audit_preserves_format_and_uses_bounded_syntax_check(self):
        replies = {"max_audit_b0": "review A", "max_audit_b1": "review B", "max_audit_adjudicator": "reviewed"}
        r = self.solve("audit", replies, prompt=py("x = 1")+"x"*14000+"TAIL FORMAT", deadline_s=2)
        review = self.client.calls["max_audit_adjudicator"][0]
        for phrase in ("TAIL FORMAT", "review A", "review B", "Python syntax OK"):
            self.assertIn(phrase, review)
        self.assertEqual(r.tool_calls, 1)
        self.assertLessEqual(self.sandbox.call_args.kwargs["timeout_s"], 2)

    def test_open_critic_and_fusion_receive_both_ends_only_public_drafts(self):
        prompt = "HEADER"+"z"*19000+"必须以表格结尾"
        for fusion in ("融合稿", ""):
            replies = {"max_open_b0_quant": "<think>PRIVATE</think>quantitative", "max_open_b1_resilience": "resilience",
                       "v2_open_critic": "fix units", "v2_open_fusion": fusion}
            r = self.solve("open_long", replies, prompt)
            for branch in ("v2_open_critic", "v2_open_fusion"):
                context = self.client.calls[branch][0]
                for phrase in ("HEADER", "必须以表格结尾", "quantitative", "resilience"):
                    self.assertIn(phrase, context)
                self.assertNotIn("PRIVATE", context)
            self.assertIn("fix units", self.client.calls["v2_open_fusion"][0])
            self.assertEqual(r.content, fusion or "quantitative")

    def test_deadline_and_fault_metrics(self):
        for mode in ("native_xhigh", "xhigh_plus_tools", "xhigh_vote_matched", "max_v1", "max_v2"):
            r = self.solve("coding", {}, mode=mode, deadline_s=0)
            m = r.to_metrics()
            # P0 fairness rule: deadline timeout is a timed-out failure, NOT an infra crash!
            self.assertTrue(m["timed_out"])
            self.assertFalse(m["infra_failed"])
            self.assertEqual(r.abort_reason, "deadline_exceeded")
            self.assertFalse(self.client.calls)
        for reason, error in [("watchdog_live_abort", "watchdog_live_abort"), ("sibling_early_exit", None)]:
            tr = trajectory("native_xhigh", "partial", aborted=True, abort_reason=reason, infra_error=error)
            r = self.solve("coding", {"native_xhigh": tr}, mode="native_xhigh")
            self.assertEqual((r.content, r.infra_failed, r.timed_out, r.abort_reason), ("", error is not None, False, reason))

    def test_matched_budget_enforced_on_max_v2_and_diagnostics_logged(self):
        good = py("def f(x): return x + 1")
        replies = {
            "max_code_b0_clean": good,
            "max_code_b1_edge": good,
            "max_code_b2_algo": good,
            "max_code_sstar_tests": py("def test_01(): assert f(1) == 2\ndef test_02(): assert f(0) == 1"),
        }
        r = self.solve("coding", replies, mode="max_v2", max_tokens_cap=900, enforce_budget_on_max=True)
        # Parallel 3 branches split 900 -> 300 each (max_tokens <= 300 and reasoning_cap + answer_budget_on_force <= 300!)
        for bid in ("max_code_b0_clean", "max_code_b1_edge", "max_code_b2_algo"):
            kw = self.client.calls[bid][1]
            self.assertLessEqual(kw["max_tokens"], 300)
            self.assertLessEqual(kw["reasoning_cap"] + kw["answer_budget_on_force"], 300)
        d = r.to_metrics()["diagnostics"]
        self.assertEqual(d["matched_budget_cap"], 900)
        self.assertEqual(d["candidate_count"], 3)
        self.assertEqual(d["candidate_complete_count"], 3)
        self.assertTrue(d["suite_generated"])
        self.assertEqual(d["suite_test_count"], 2)
        self.assertFalse(d["import_only_fallback"])

    def test_svg_both_internal_sandbox_calls_obey_one_deadline(self):
        from src.verifiers import svg_runtime
        html = "<html><svg></svg><script>let x = 0</script></html>"
        replies = {"xht_initial": html, "tool_svg_repair_1": "no repair"}
        fake = SandboxResult(True, 0, "", "")
        with patch.object(svg_runtime, "run_node_sandboxed", return_value=fake) as syntax, \
             patch.object(svg_runtime, "_run_bounded_popen", return_value=fake) as runtime, \
             patch.object(svg_runtime.tempfile, "TemporaryDirectory") as tmp, \
             patch.object(svg_runtime.Path, "write_text"), patch.object(svg_runtime.Path, "exists", return_value=False):
            tmp.return_value.__enter__.return_value = "/unused"
            r = self.solve("html_svg", replies, mode="xhigh_plus_tools", deadline_s=2)
        for call in (syntax.call_args, runtime.call_args):
            self.assertTrue(0 < call.kwargs["timeout_s"] <= 2)
            self.assertFalse(call.kwargs["cancel_event"].is_set())
        self.assertIs(syntax.call_args.kwargs["cancel_event"], runtime.call_args.kwargs["cancel_event"])
        self.assertEqual(r.tool_calls, 1)

    def test_svg_rejects_regression_and_accepts_improvement(self):
        scores = {"A": .6, "B": .5, "C": .4, "D": .7}
        def svg(instance, html, checks):
            return dict(score=scores[html], passed=False, failed=["motion"], details={})
        with patch.object(engine._SolveRun, "svg", svg):
            replies = {"max_svg_b0": "A", "max_svg_b1": "B", "max_svg_repair_1": "```html\nC\n```",
                       "max_svg_repair_2": "```html\nD\n```"}
            r = self.solve("html_svg", replies)
        self.assertIn("HTML:\nA", self.client.calls["max_svg_repair_2"][0])
        self.assertEqual(r.content, "```html\nD\n```")



class V3Tests(unittest.TestCase):
    def solve(self, prompt, route, replies, **kwargs):
        return EngineTests.solve(self, route, replies, prompt, mode="max_v3", **kwargs)

    def cert(self, clause, expression="sum([1,2])", method="substitution", control=True):
        checked = "answer" if control else "3"
        return py(f"""def solve(): return {expression}
def certificate(answer):
    return dict(method={method!r},derivation='evaluate both terms',checks=[
        dict(kind='answer',clause={clause!r},actual={checked},expected=3)])""")

    def test_consensus_executes_backcheck(self):
        prompt="Compute the sum. FINAL_ANSWER:"
        replies={"v3_math_fast_0":py("print('VERIFIED_RESULT:',1+2)"),
                 "v3_math_fast_1":py("print('VERIFIED_RESULT:',6//2)"),
                 "v3_math_backcheck":self.cert("Compute the sum"),"v2_math_format":"FINAL_ANSWER: 3"}
        r=self.solve(prompt,"math_logic",replies)
        self.assertEqual((r.content,r.tool_calls,r.early_exit_reason),("FINAL_ANSWER: 3",3,"v3_verified_certificate"))
        self.assertTrue(r.diagnostics["certificates"][0]["verified"])
        self.assertEqual(set(r.diagnostics["deepconf_shadow"]),set(replies))

    def test_blind_plan_precedes_reveal_and_section_reread(self):
        prompt="Head\n## Section 1\n"+"h"*8000+"\n## Section 9\nEach desk gets three lamps.\n## Section 12\n"+"z"*8000+"\nFINAL_ANSWER:"
        replies={"v3_math_fast_0":"Section 9 ALPHA\n"+py("print('VERIFIED_RESULT: 4')"),
                 "v3_math_fast_1":"Section 9 BETA\n"+py("print('VERIFIED_RESULT: 3')"),
                 "v3_math_blind":"Section 9. Distinguish total vs per-desk.",
                 "v3_math_certify":self.cert("Each desk gets three lamps."),"v2_math_format":"FINAL_ANSWER: 3"}
        r=self.solve(prompt,"math_logic",replies)
        blind=self.client.calls["v3_math_blind"][0]
        for excluded in ("ALPHA","BETA","VERIFIED_RESULT: 4"):
            self.assertNotIn(excluded,blind)
        revealed=self.client.calls["v3_math_certify"][0]
        for included in ("ALPHA","BETA","total vs per-desk","CITED ORIGINAL SECTIONS:\n## Section 9\nEach desk"):
            self.assertIn(included,revealed)
        self.assertEqual(r.content,"FINAL_ANSWER: 3")

    def test_constant_certificate_unknown_and_failed_execution_cannot_stop(self):
        for second in (self.cert("Sum",expression="'unknown'"),py("def solve(): raise TimeoutError()"),
                       self.cert("Sum",method="recurrence")):
            replies={"v3_math_fast_0":"no script","v3_math_fast_1":"no script",
                     "v3_math_blind":"inspect bounds","v3_math_certify":self.cert("Sum",control=False),
                     "v3_math_recheck":second,"v3_math_review":"Unresolved"}
            r=self.solve("Sum","math_logic",replies)
            self.assertEqual(r.content,"Unresolved")
            self.assertIsNone(r.early_exit_reason)
            self.assertFalse(any(c["verified"] for c in r.diagnostics["certificates"]))

    def test_partial_tests_minimal_case_and_repair_evidence(self):
        prompt="Return the square. Preserve inputs."
        tests=("```python\ndef test_square(case=(100,2,3)):\n"
               "    \"\"\"Return the square.\"\"\"\n    observed=f(case)\n    assert observed == case**2\n"
               "def test_unsupported():\n    \"\"\"Invented clause\"\"\"\n    assert False\n"
               "def test_truncated(x=")
        replies={"v3_code_0":py("def f(x): return 0"),"v3_code_1":py("def f(x): return 0"),
                 "v3_code_2":py("def f(x): return 0"),"v3_atomic_tests":tests,
                 "v3_test_spec_review":'{"approved":["test_square","test_unsupported"]}',
                 "v3_code_repair_1":py("def f(x): return x*x")}
        r=self.solve(prompt,"coding",replies,max_workers_cap=2)
        self.assertEqual(self.client.worker_limits,[2])
        feedback=self.client.calls["v3_code_repair_1"][0]
        for item in ("def test_square","Return the square.",'"case": 2',"observed","AssertionError"):
            self.assertIn(item,feedback)
        self.assertNotIn("test_unsupported",feedback)
        self.assertEqual(r.content,replies["v3_code_repair_1"])
        d=r.diagnostics
        self.assertEqual((d["candidate_count"],d["candidate_complete_count"],d["suite_test_count"],
                          d["assertions_executed"],d["import_only_fallback"]),(3,3,1,6,False))
        self.assertEqual(len(d["candidate_codes"]),3)

    def test_rejected_assertions_never_eliminate_candidates(self):
        code=py("def f(x): return x")
        replies={f"v3_code_{i}":code for i in range(3)}
        replies.update(v3_atomic_tests=py('def test_x():\n    """Return x."""\n    assert f(1)==2'),
                       v3_test_spec_review='{"approved":[]}')
        r=self.solve("Return x.","coding",replies)
        self.assertTrue(r.diagnostics["import_only_fallback"])
        self.assertEqual(r.diagnostics["assertions_executed"],0)

    def test_open_calculation_and_conditional_patch(self):
        for outstanding in (False,True):
            replies={"v3_open_0":"design A","v3_open_1":"design B",
                     "v3_open_calculator":py('import json\nprint("BUDGET:",json.dumps(dict(quantity="mean_power",unit="W",value=12/4)))'),
                     "v3_open_fusion":"draft",
                     "v3_open_remaining":json.dumps({"unmet":[{"clause":"Include margin","defect":"missing"}] if outstanding else []})}
            if outstanding: replies["v3_open_patch"]="draft with margin"
            r=self.solve("Include margin","open_long",replies)
            self.assertEqual(r.content,"draft with margin" if outstanding else "draft")
            self.assertTrue(r.diagnostics["budget_check_ok"])
            self.assertIn('"value": 3.0',self.client.calls["v3_open_fusion"][0])

    def test_arithmetic_audit_exercises_fixture_static_fallback(self):
        reviewers={"max_audit_b0":"A","max_audit_b1":"B"}
        code=py("def double(n): return n+n+1")
        r=self.solve("Return twice n.\n"+code,"audit",dict(reviewers,v3_audit_examples=json.dumps({
            "examples":[{"args":[2],"expected":4,"clause":"Return twice n."}]}),v3_audit_verdict="off by one"))
        self.assertEqual(r.diagnostics["functional_examples"][0]["observed"],5)
        self.assertIn('"expected": 4',self.client.calls["v3_audit_verdict"][0])
        self.solve("Security review\n"+code,"audit",dict(reviewers,max_audit_adjudicator="static"))
        self.assertNotIn("v3_audit_examples",self.client.calls)
        self.assertIn("ast.parse",self.sandbox.call_args.args[0])

    def test_single_tool_control_reserves_tokens_and_shares_test_feedback(self):
        tr=trajectory("xht_initial",py("def f(x): return 0"),budget_charge_tokens=75)
        replies={"xht_initial":tr,"tool_code_selftest":py('def test_x(case=(1,)):\n    """Return x."""\n    assert f(case)==case'),
                 "v3_test_spec_review":'{"approved":["test_x"]}',"tool_code_repair_1":py("def f(x): return x")}
        r=EngineTests.solve(self,"coding",replies,"Return x.","xhigh_plus_tools",max_tokens_cap=100)
        self.assertEqual(self.client.calls["xht_initial"][1]["max_tokens"],75)
        self.assertIn("def test_x",self.client.calls["tool_code_repair_1"][0])
        self.assertEqual((r.diagnostics["tool_reserve_tokens"],r.diagnostics["assertions_executed"]),(25,2))

    def test_shadow_records_warm_windows_without_stopping(self):
        event={"choices":[{"delta":{"content":"x"},"logprobs":{"content":[{"top_logprobs":[{"logprob":-1}]}]}}]}
        payload=sse(event)*260+DONE
        with HTTPPeer(lambda path,body,sock:sock.sendall(HEAD+payload)):
            tr=DeepConfClient("http://local",{}).generate_trajectory([],shadow_confidence=True)
        self.assertEqual((tr.content_tokens,tr.warmed_min_conf,tr.pruned_early),(260,1.,False))
        tr.branch_id="v3_open_0"
        r=self.solve("Design","open_long",{"v3_open_0":tr,"v3_open_1":"B","v3_open_calculator":py('print(\'BUDGET: {"quantity":"rate","unit":"Hz","value":3}\')'),
                     "v3_open_fusion":"final","v3_open_remaining":'{"unmet":[]}'})
        shadow=r.diagnostics["deepconf_shadow"]
        self.assertTrue(all(shadow["v3_open_0"]["would_prune"].values()))
        self.assertIsNone(shadow["v3_open_1"]["would_prune"]["2.0"])

    def test_v2_bridge_uses_original_stages(self):
        replies={"max_open_b0_quant":"A","max_open_b1_resilience":"B","v2_open_critic":"crit","v2_open_fusion":"done"}
        r=EngineTests.solve(self,"open_long",replies)
        self.assertEqual(r.content,"done")
        self.assertNotIn("deepconf_shadow",r.diagnostics)
        self.assertNotIn("shadow_confidence",self.client.calls["max_open_b0_quant"][1])

    def test_v31_natural_think_gets_full_budget_and_forced_close_obeys_cap(self):
        # 1. Under matched budget, natural </think> callers keep full cap_limit on max_tokens
        # instead of being truncated at reasoning_cap + 32.
        replies={"v3_math_fast_0":py("print('VERIFIED_RESULT:', 1+2)"),
                 "v3_math_fast_1":py("print('VERIFIED_RESULT:', 6//2)"),
                 "v3_math_backcheck":self.cert("Compute sum"),"v2_math_format":"FINAL_ANSWER: 3"}
        self.solve("Compute sum. FINAL_ANSWER:","math_logic",replies,
                   max_tokens_cap=16384,enforce_budget_on_max=True)
        fast_kw=self.client.calls["v3_math_fast_0"][1]
        self.assertEqual(fast_kw["max_tokens"],2100)
        self.assertEqual(fast_kw["reasoning_cap"],500)
        self.assertEqual(fast_kw["answer_budget_on_force"],1600)
        # 2. When forced </think> fires, continuation n_predict and total charge stay <= max_tokens.
        seen_n_predict=[]
        def serve(path,body,sock):
            if path.endswith("completions"):
                data=delta(reasoning_content="t")*50
            elif path=="/apply-template":
                data=b'{"prompt":"P"}'
            else:
                seen_n_predict.append(body["n_predict"])
                data=sse({"content":"ok"})+sse({"stop":True,"tokens_predicted":30,"tokens_cached":5})
            sock.sendall(HEAD+data)
        with HTTPPeer(serve):
            tr=DeepConfClient("http://local",{}).generate_trajectory(
                [],max_tokens=100,reasoning_cap=50,answer_budget_on_force=80)
        self.assertEqual(seen_n_predict,[34])
        self.assertLessEqual(tr.budget_charge_tokens,100)
        self.assertFalse(tr.aborted)

    def test_v31_certificate_accepts_list_dict_derivation_and_rejects_empty(self):
        prompt="Compute   the\nsum. FINAL_ANSWER:"
        for deriv,expected_ok in [("{'steps': 1}",True),("['a','b']",True),("''",False),("[]",False),("{}",False)]:
            cert_code=py(f"""def solve(): return 3
def certificate(answer):
    return dict(method='substitution',derivation={deriv},checks=[
        dict(kind='answer',clause='Compute the sum.',actual=answer,expected=3)])""")
            replies={"v3_math_fast_0":py("print('VERIFIED_RESULT:', 1+2)"),
                     "v3_math_fast_1":py("print('VERIFIED_RESULT:', 6//2)"),
                     "v3_math_backcheck":cert_code,"v3_math_recheck":cert_code,
                     "v2_math_format":"FINAL_ANSWER: 3","v3_math_review":"FINAL_ANSWER: 3"}
            with self.subTest(deriv=deriv):
                r=self.solve(prompt,"math_logic",replies)
                self.assertEqual(r.diagnostics["certificates"][0]["verified"],expected_ok)

    def test_v31_long_doc_traceback_stays_compact_and_review_keeps_full_prompt(self):
        middle="Ticket 213 | Hall B | open 10..20"
        prompt="Head\n## Section 1\n"+"x"*7000+"\n## Section 12\n"+middle+"\n## Section 25\n"+"y"*7000+"\nFINAL_ANSWER:"
        replies={
            "v3_math_fast_0":"Section 1\n"+py("raise KeyError('BOOM_SHORT_ERR')"),
            "v3_math_fix_0":py("print('VERIFIED_RESULT: 10')"),
            "v3_math_fast_1":"Section 1\n"+py("print('VERIFIED_RESULT: 20')"),
            "v3_math_blind":"Section 1 check.",
            "v3_math_certify":py("def solve(): raise ValueError('CERT_FAIL_CLEAN')"),
            "v3_math_recheck":py("def solve(): raise ValueError('RECHECK_FAIL_CLEAN')"),
            "v3_math_review":"FINAL_ANSWER: 20",
        }
        r=self.solve(prompt,"math_logic",replies)
        fix_prompt=self.client.calls["v3_math_fix_0"][0]
        self.assertIn("BOOM_SHORT_ERR",fix_prompt)
        self.assertNotIn("OUTPUT_LIMIT_EXCEEDED",fix_prompt)
        review_prompt=self.client.calls["v3_math_review"][0]
        self.assertIn(middle,review_prompt)
        self.assertEqual(r.content,"FINAL_ANSWER: 20")

    def test_v31_coding_ignores_example_snippet_and_prefers_reasoned_def(self):
        # v3_code_0 has r=0, high conf, and trailing example block without def; v3_code_1 reasoned and defined allocate.
        b0=trajectory("v3_code_0",py("def allocate(e): return []")+"\nExample:\n"+py("events = [(1, [])]"),conf=11.0)
        b1=trajectory("v3_code_1",py("def allocate(e): return ['ok']"),conf=6.5)
        b1.reasoning_tokens=800
        b2=trajectory("v3_code_2",py("events = [1, 2, 3]"),conf=12.0)
        replies={"v3_code_0":b0,"v3_code_1":b1,"v3_code_2":b2,"v3_atomic_tests":"no tests"}
        r=self.solve("Implement def allocate(events):","coding",replies)
        # Candidate 0's extracted code must be def allocate (not events = [...]), and reasoned b1 wins tie over r=0 b0.
        self.assertIn("def allocate(e): return []",r.diagnostics["candidate_codes"][0])
        self.assertEqual(r.content,py("def allocate(e): return ['ok']"))

    def test_v31b_long_doc_certificate_accepts_preamble_answer_clause(self):
        prompt=("Compute total meters for the season.\n## Section 1\n"+"x"*6500+
                "\n## Section 9\nRule A: multiply by 2.\nFINAL_ANSWER:")
        cert_code=py("""def solve(): return 10
def certificate(answer):
    return dict(method='substitution',derivation='applied rule A',checks=[
        dict(kind='answer',clause='Compute total meters for the season.',actual=answer,expected=10),
        dict(kind='clause',clause='Rule A: multiply by 2.',actual=2,expected=2)])""")
        replies={
            "v3_math_fast_0":'RULE: {"section": 9, "quote": "Rule A: multiply by 2."}\n'+py("print('VERIFIED_RESULT: 10')"),
            "v3_math_fast_1":'RULE: {"section": 9, "quote": "Rule A: multiply by 2."}\n'+py("print('VERIFIED_RESULT:', 5*2)"),
            "v3_math_backcheck":cert_code,"v2_math_format":"FINAL_ANSWER: 10",
        }
        r=self.solve(prompt,"math_logic",replies)
        self.assertEqual((r.content,r.early_exit_reason),("FINAL_ANSWER: 10","v3_verified_certificate"))
        self.assertTrue(r.diagnostics["certificates"][0]["verified"])
        self.assertEqual(r.diagnostics["certificates"][0]["source_sections"]["Compute total meters for the season."],"0")
        self.assertEqual(r.diagnostics["certificates"][0]["source_sections"]["Rule A: multiply by 2."],"9")



class V4Tests(unittest.TestCase):
    short_prompt = "Sum one through four. FINAL_ANSWER:"
    short_a = py("""def solve():
    return sum(range(1, 5))

def check(answer):
    expected = 4 * (4 + 1) // 2
    assert answer == expected""")
    short_b = py("""def solve():
    n = 4
    return n * (n + 1) // 2

def check(answer):
    assert answer == sum(range(1, 5))""")
    short_cert = py("""def solve(): return sum(range(1, 5))
def certificate(answer):
    return dict(method='enumeration', derivation='explicit sum', checks=[
        dict(kind='answer', clauses=['Sum one through four.'], actual=answer, expected=sum(range(1, 5)))])""")
    public = "Functional audit. add_one(n) must return n + 1. Submit verify_bug(). End with FINAL_JSON:\n"+py(
        "def add_one(n):\n    return n + 2")
    witness = py("def verify_bug():\n    actual = add_one(4)\n    assert actual == 5")
    defect = '\nFINAL_JSON: {"has_bugs":true}'

    def solve(self, route, replies, prompt=None, mode="max_v4", cap=16384, **kwargs):
        return EngineTests.solve(self, route, replies, prompt or self.short_prompt, mode, max_tokens_cap=cap,
                                 enforce_budget_on_max=True, **kwargs)

    def short_replies(self):
        return {"v4_math_fast_0": self.short_a, "v4_math_fast_1": self.short_b,
                "v4_math_format": "FINAL_ANSWER: 10"}

    def test_v4_fast_math_uses_executed_independent_negative_controls(self):
        r = self.solve("math_logic", self.short_replies())
        self.assertEqual((r.content, r.early_exit_reason), ("FINAL_ANSWER: 10", "v4_math_checked_consensus"))
        self.assertEqual(r.tool_calls, 2)
        self.assertEqual(r.diagnostics["charged_completion_tokens"], 3)
        self.assertIn("Encode the given short problem", self.client.calls["v4_math_fast_0"][0])
        self.assertNotIn("PROBLEM_TEXT", self.client.calls["v4_math_fast_0"][0])
        self.assertEqual(set(self.client.calls), {"v4_math_fast_0", "v4_math_fast_1", "v4_math_format"})
        self.assertTrue(all(kwargs["reasoning_cap"] is not None and kwargs["enable_loop_guard"]
                            and kwargs["shadow_confidence"]
                            and kwargs["reasoning_effort"] in {"low", "high", "xhigh", "off"}
                            for _, kwargs in self.client.calls.values()))

    def test_v4_fast_math_gates_missing_dead_weak_duplicate_and_truncated_checks(self):
        incomplete = trajectory("v4_math_fast_1", self.short_b)
        incomplete.finish_reason = "length"
        variants = (
            py("def solve(): return sum(range(1,5))"),
            self.short_b.replace("    assert answer", "    if False: assert answer"),
            self.short_b.replace("assert answer == sum(range(1, 5))", "assert answer == answer"),
            self.short_b.replace("assert answer == sum(range(1, 5))", "assert answer == 10"),
            self.short_a.replace("4 * (4 + 1) // 2", "11-1"),
            incomplete,
        )
        for variant in variants:
            with self.subTest(variant=variant):
                replies = dict(self.short_replies(), v4_math_fast_1=variant, v4_math_certify=self.short_cert)
                r = self.solve("math_logic", replies)
                self.assertEqual(r.early_exit_reason, "v4_math_verified_certificate")
                self.assertTrue(r.diagnostics["certificates"][0]["verified"])

    def test_v4_exact_recurrence_uses_strict_certificate_and_one_retry(self):
        bad = self.short_cert.replace("'enumeration'", "'substitution'")
        r = self.solve("math_logic", dict(self.short_replies(), v4_math_certify=bad, v4_math_recheck=self.short_cert),
                       self.short_prompt+" Use an exact recurrence with index 10^{17}.")
        self.assertEqual([c["verified"] for c in r.diagnostics["certificates"]], [False, True])
        self.assertEqual(r.early_exit_reason, "v4_math_verified_certificate")
        self.assertNotIn("v4_math_review", self.client.calls)

    def test_v4_certificate_rejects_type_mismatch_or_changed_expected(self):
        false_cert = self.short_cert.replace("expected=sum(range(1, 5))", "expected=float(10)")
        second_false = self.short_cert.replace("expected=sum(range(1, 5))", "expected=answer")
        r = self.solve("math_logic", dict(self.short_replies(), v4_math_fast_1="",
                       v4_math_certify=false_cert, v4_math_recheck=second_false, v4_math_review="Needs review"))
        self.assertEqual(r.content, "Needs review")
        self.assertIsNone(r.early_exit_reason)
        self.assertEqual([c["verified"] for c in r.diagnostics["certificates"]], [False, False])

    def test_v4_short_math_fraction_control_and_wrong_formatter(self):
        a = py("""from fractions import Fraction
def solve():
    return str(Fraction(2, 4))
def check(answer):
    ratio = Fraction(answer)
    assert answer == str(Fraction(1, 2))
    assert ratio * 2 == 1""")
        b = py("""from fractions import Fraction
def solve():
    numerator, denominator = 3, 6
    return str(Fraction(numerator, denominator))
def check(answer):
    assert answer == str(Fraction(2, 4))""")
        replies = {"v4_math_fast_0": a, "v4_math_fast_1": b,
                   "v4_math_format": "FINAL_ANSWER: 1/2\nFINAL_ANSWER: 1/3"}
        r = self.solve("math_logic", replies, "Return the reduced fraction. FINAL_ANSWER:")
        self.assertEqual(r.content, "FINAL_ANSWER: 1/2")

    @staticmethod
    def long_fixture():
        rule = "Include both marked records and ignore memos."
        close = "Sum the lengths in the source."
        prompt = (close+"\nItem｜2\n## Section 1\n"+("Historical memo unrelated to any record.\n"*170)
                  +"## Section 9\n"+rule+"\n## Section 10\nItem｜3\nCite the controlling sections. FINAL_ANSWER:")
        forward = 'RULE: '+json.dumps({"section": None, "quote": close})+"\nSCAN_COMPLETE"
        reverse = trajectory("v4_long_scan_rev", 'RULE: '+json.dumps({"section": 9, "quote": rule})+"\nSCAN_COMPLETE",
                             cached_tokens=1400)
        script_a = py("""def solve():
    values = [int(ln.split('｜')[1]) for ln in PROBLEM_TEXT.splitlines() if ln.startswith('Item｜')]
    assert values
    return sum(values), len(values)
def check(answer):
    assert answer == 2 + 3""")
        script_b = py(r"""import re
def solve():
    matches = re.findall(r'^Item｜(\d+)$', PROBLEM_TEXT, re.M)
    total = 0
    for v in matches:
        total += int(v)
    assert matches
    return total, len(matches)
def check(answer):
    assert answer == 10 // 2""")
        return prompt, rule, {"v4_long_scan_fwd": forward, "v4_long_scan_rev": reverse,
                               "v4_long_solve_0": script_a, "v4_long_solve_1": script_b,
                               "v4_math_format": "Section 9 applies.\nFINAL_ANSWER: 5"}

    def test_v4_long_doc_true_shared_prefix_grounding_and_tiny_formatter(self):
        prompt, rule, replies = self.long_fixture()
        r = self.solve("math_logic", replies, prompt)
        fwd, rev = (self.client.messages[f"v4_long_scan_{d}"] for d in ("fwd", "rev"))
        self.assertEqual(fwd[:-1], rev[:-1])
        self.assertNotEqual(fwd[-1], rev[-1])
        self.assertEqual(fwd[1], {"role": "user", "content": prompt})
        self.assertEqual(list(self.client.calls)[:2], ["v4_long_scan_fwd", "v4_long_scan_rev"])
        self.assertTrue(all(self.client.calls[f"v4_long_scan_{d}"][1]["cache_prompt"] for d in ("fwd", "rev")))
        solve = self.client.calls["v4_long_solve_0"][0]
        fmt = self.client.calls["v4_math_format"][0]
        self.assertIn(rule, solve)
        self.assertIn("Item｜2", solve)
        self.assertIn(rule, fmt)
        self.assertLess(len(fmt), 2000)
        self.assertNotIn(prompt, solve)
        self.assertEqual(r.content, "Section 9 applies.\nFINAL_ANSWER: 5")
        self.assertEqual(r.early_exit_reason, "v4_long_checked_consensus")
        self.assertEqual(r.diagnostics["long_document"]["reverse_cached_tokens"], 1400)
        self.assertEqual([c["parsed_records"] for c in r.diagnostics["math_evidence"]], [2, 2])

    def test_v4_long_doc_zero_records_retry_on_verbatim_source(self):
        prompt, _, replies = self.long_fixture()
        replies["v4_long_fix_0"] = replies["v4_long_solve_0"]
        replies["v4_long_solve_0"] = py("""def solve():
    rows = [ln for ln in PROBLEM_TEXT.splitlines() if ln.startswith('Item|')]
    return len(rows), len(rows)
def check(answer):
    assert answer == sum([])""")
        r = self.solve("math_logic", replies, prompt)
        self.assertEqual(r.early_exit_reason, "v4_long_checked_consensus")
        self.assertIn("Item｜2", self.client.calls["v4_long_fix_0"][0])
        self.assertIn("positive count", self.client.calls["v4_long_fix_0"][0])
        self.assertNotIn("v4_long_fix_1", self.client.calls)

    def test_v4_long_doc_ungrounded_scan_and_parse_count_disagreement_never_fast_exit(self):
        for unsigned_scan in (True, False):
            with self.subTest(unsigned_scan=unsigned_scan):
                prompt, rule, replies = self.long_fixture()
                if unsigned_scan:
                    replies["v4_long_scan_rev"] = 'RULE: {"section": 9, "quote": "invented"}\nSCAN_COMPLETE'
                else:
                    replies["v4_long_solve_1"] = replies["v4_long_solve_1"].replace("len(matches)", "len(matches)+1")
                clause = "Sum the lengths in the source." if unsigned_scan else rule
                cert = ("def solve():\n"
                        "    values = [int(line.split('｜')[1]) for line in PROBLEM_TEXT.splitlines() "
                        "if line.startswith('Item｜')]\n"
                        "    return sum(values), len(values)\n"
                        "def certificate(answer):\n    ") + (
                    "return dict(method='substitution',derivation='sum',checks=[dict(kind='answer',"
                    f"clauses=['Sum the lengths in the source.',{clause!r}],actual=answer,expected=sum([2,3]))])")
                replies["v4_long_certify"] = py(cert)
                r = self.solve("math_logic", replies, prompt)
                self.assertEqual(r.early_exit_reason, "v4_long_verified_certificate")
                self.assertEqual(r.diagnostics["long_document"]["scans_grounded"], not unsigned_scan)
                if unsigned_scan:
                    self.assertIn(prompt, self.client.calls["v4_long_solve_0"][0])
                    self.assertEqual(self.client.worker_limits[0], 1)

    def test_v4_long_doc_unnumbered_keeps_verbatim_middle_clause(self):
        prompt, rule, replies = self.long_fixture()
        prompt = "\n".join(line for line in prompt.splitlines() if not line.startswith("## Section"))
        replies["v4_long_scan_rev"] = 'RULE: '+json.dumps({"section": None, "quote": rule})+"\nSCAN_COMPLETE"
        r = self.solve("math_logic", replies, prompt)
        self.assertIn(rule, self.client.calls["v4_long_solve_1"][0])
        self.assertEqual(r.early_exit_reason, "v4_long_checked_consensus")

    def test_v4_long_doc_certificate_cannot_promote_a_zero_record_parse(self):
        prompt, rule, replies = self.long_fixture()
        replies["v4_long_solve_1"] = replies["v4_long_solve_1"].replace("len(matches)", "len(matches)+1")
        bad = py(f"""def solve():
    rows = [line for line in PROBLEM_TEXT.splitlines() if line.startswith('Item|')]
    return len(rows), len(rows)
def certificate(answer):
    return dict(method='substitution',derivation='sum',checks=[
        dict(kind='answer',clauses=['Sum the lengths in the source.',{rule!r}],actual=answer,expected=0)])""")
        r = self.solve("math_logic", dict(replies, v4_long_certify=bad, v4_long_recheck=bad,
                                         v4_long_review="Could not verify the parse."), prompt)
        self.assertIsNone(r.early_exit_reason)
        self.assertTrue(all(not cert["verified"] for cert in r.diagnostics["certificates"]))
        self.assertEqual(r.content, "Could not verify the parse.")

    def test_v4_open_budget_reservation_repair_and_local_patch(self):
        calc = py("print('BUDGET: {\"quantity\":\"energy\",\"unit\":\"Wh\",\"value\":12}')")
        a = trajectory("v4_open_calc", py("raise ValueError('wrong unit')"), budget_charge_tokens=2048)
        b = trajectory("v4_open_arch", "Outline only", budget_charge_tokens=2048)
        draft = "Part 1. Energy design.\nPart 2. Testing."
        p = "Provide an energy design. Include a margin."
        r = self.solve("open_long", {
            "v4_open_calc": a, "v4_open_arch": b, "v4_open_calc_fix": calc, "v4_open_deliver": draft,
            "v4_open_remaining": '{"unmet":[{"clause":"Include a margin.","defect":"no margin"}]}',
            "v4_open_patch": '{"edits":[{"before":"Energy design.","after":"Energy design with 4 Wh margin."}]}',
        }, p)
        self.assertEqual(r.content, "Part 1. Energy design with 4 Wh margin.\nPart 2. Testing.")
        self.assertEqual(r.diagnostics["open_delivery_cap"], 8192)
        self.assertEqual(sum(self.client.calls[name][1]["max_tokens"] for name in ("v4_open_calc", "v4_open_arch")), 4096)
        self.assertIn("wrong unit", self.client.calls["v4_open_calc_fix"][0])
        self.assertNotIn("Outline only", self.client.calls["v4_open_calc_fix"][0])
        self.assertIn('"value": 12', self.client.calls["v4_open_deliver"][0])
        self.assertTrue(r.diagnostics["open_patch_applied"])
        self.assertLessEqual(r.diagnostics["charged_completion_tokens"], 16384)

    def test_v4_open_low_balance_skips_patch_without_replacing_deliverable(self):
        replies = {
            "v4_open_calc": trajectory("v4_open_calc", "", budget_charge_tokens=2048),
            "v4_open_arch": trajectory("v4_open_arch", "Outline", budget_charge_tokens=2048),
            "v4_open_calc_fix": trajectory("v4_open_calc_fix", "", budget_charge_tokens=1400),
            "v4_open_deliver": trajectory("v4_open_deliver", "Final draft", budget_charge_tokens=8192),
            "v4_open_remaining": trajectory("v4_open_remaining",
                '{"unmet":[{"clause":"Include a margin.","defect":"no margin"}]}', budget_charge_tokens=800),
        }
        r = self.solve("open_long", replies, "Include a margin.")
        self.assertEqual(r.content, "Final draft")
        self.assertFalse(r.diagnostics["budget_check_ok"])
        self.assertNotIn("v4_open_patch", self.client.calls)
        self.assertEqual(r.diagnostics["charged_completion_tokens"], 14488)

    def test_v4_audit_early_exit_requires_agreed_strict_clean_json(self):
        clean = 'Review text.\nFINAL_JSON: {"bugs":[],"has_bugs":false,"bug_count":0}'
        reordered = 'FINAL_JSON: {"has_bugs":false,"bug_count":0,"bugs":[]}'
        positive = 'FINAL_JSON: {"has_bugs":true,"bugs":["off by one"]}'
        malformed = 'FINAL_JSON: {"has_bugs":null,"has_bugs":false,"bug_count":0,"bugs":[]}'
        for a, b, early in ((clean, reordered, True), (clean, positive, False),
                            (positive, positive, False), (malformed, malformed, False)):
            with self.subTest(early=early, initial=a):
                r = self.solve("audit", {"v4_audit_b0": a, "v4_audit_b1": b,
                                       "max_audit_adjudicator": clean}, "Audit the proof. End with FINAL_JSON:")
                self.assertEqual(r.early_exit_reason == "v4_audit_clean_consensus", early)
                self.assertEqual("max_audit_adjudicator" not in self.client.calls, early)
                self.assertEqual(self.client.batches[0][1], ["v4_audit_b0", "v4_audit_b1"])

    def test_v4_public_repro_normalizes_trailing_fix_and_shares_checker(self):
        draft = self.witness+"\nProposed correction:\n"+py("def add_one(n): return n+1")+self.defect
        for mode in ("max_v4", "xhigh_plus_tools"):
            with self.subTest(mode=mode):
                r = self.solve("audit", {"v4_audit_b0": "candidate", "v4_audit_b1": "challenge",
                                        "v4_audit_verdict": draft, "xht_initial": draft}, self.public, mode)
                self.assertEqual(r.content, self.witness+self.defect)
                self.assertEqual(r.diagnostics["public_repro_checks"], ["assertion_on_public_target"])
                self.assertEqual(r.tool_calls, 1)
                self.assertNotIn("v4_audit_repro_fix", self.client.calls)

    def test_v4_public_repro_routes_without_verdict_field_and_accepts_annotations(self):
        prompt = self.public.replace("def add_one(n):", "def add_one(n: int) -> int:")
        client = MockClient({"xht_initial": self.witness+self.defect})
        with patch.object(engine, "run_python_sandboxed", side_effect=local_sandbox):
            r = engine.Qwen4MaxEngine(client).solve(prompt, mode="xhigh_plus_tools")
        self.assertEqual(r.route, "audit")
        self.assertEqual(r.diagnostics["public_repro_checks"], ["assertion_on_public_target"])

    def test_v4_public_repro_rejects_shadow_import_introspection_and_target_returning_clean(self):
        for bad in (
            py("def verify_bug():\n    add_one = 0\n    assert add_one == 4"),
            py("def verify_bug():\n    assert add_one.__code__ is not None"),
            py("def verify_bug():\n    assert add_one(4) == 6"),
            py("def verify_bug():\n    assert add_one(4) == 5\nverify_bug()"),
        ):
            with self.subTest(bad=bad):
                r = self.solve("audit", {"xht_initial": bad+self.defect,
                                        "v4_audit_repro_fix": self.witness+self.defect},
                               self.public, "xhigh_plus_tools")
                self.assertEqual(r.content, self.witness+self.defect)
                self.assertEqual(len(r.diagnostics["public_repro_checks"]), 2)
                self.assertEqual(r.diagnostics["public_repro_checks"][-1], "assertion_on_public_target")

    def test_v4_security_audit_stays_static_even_with_verify_bug_request(self):
        r = self.solve("audit", {"v4_audit_b0": "A", "v4_audit_b1": "B",
                                "v4_audit_static": "Static evidence."}, "Security review.\n"+self.public)
        self.assertEqual(r.content, "Static evidence.")
        self.assertEqual(r.tool_calls, 0)
        self.assertNotIn("v4_audit_repro_fix", self.client.calls)

    def test_v4_matched_budget_exhausts_and_never_launches_unfunded_stage(self):
        first = trajectory("v4_math_fast_0", self.short_a, budget_charge_tokens=6)
        second = trajectory("v4_math_fast_1", self.short_b, budget_charge_tokens=5)
        r = self.solve("math_logic", {"v4_math_fast_0": first, "v4_math_fast_1": second}, cap=11)
        self.assertEqual(r.content, "FINAL_ANSWER: 10")
        self.assertEqual(r.diagnostics["charged_completion_tokens"], 11)
        self.assertEqual(sum(kwargs["max_tokens"] for _, kwargs in self.client.calls.values()), 11)
        self.assertNotIn("v4_math_format", self.client.calls)

    def test_v4_optional_formatter_timeout_preserves_verified_answer(self):
        stalled = trajectory("v4_math_format", "", budget_charge_tokens=340, aborted=True,
                             abort_reason="deadline_exceeded", infra_error="deadline_exceeded")
        r = self.solve("math_logic", dict(self.short_replies(), v4_math_format=stalled), deadline_s=80)
        self.assertEqual(r.content, "FINAL_ANSWER: 10")
        self.assertFalse(r.timed_out)
        self.assertEqual(r.diagnostics["charged_completion_tokens"], 342)
        self.assertEqual(self.client.calls["v4_math_format"][1]["timeout"], 15)

    def test_v4_applies_optional_edits_only_when_all_anchors_are_safe(self):
        edits = [{"before": "Repeated item", "after": "Updated item"}, {"before": "Matters", "after": "Works"}]
        draft = "Repeated item. Matters. Repeated item."
        self.assertEqual(engine._v4_apply_edits(draft, edits), draft)
        edits[0]["before"] = "Repeated item. Matters"
        self.assertEqual(engine._v4_apply_edits(draft, edits), draft)

    def test_v4_public_repro_allows_loop_and_fstring_while_blocking_fstring_introspection(self):
        good = py(
            "def verify_bug():\n"
            "    for x in (1, 4):\n"
            "        got = add_one(x)\n"
            "        assert got == x + 1, f'add_one({x})={got}'\n"
        )
        evil = py(
            "def verify_bug():\n"
            "    assert add_one(4) == 5, f'{add_one.__code__}'\n"
        )
        r = self.solve("audit", {"xht_initial": good + "\n" + py("def add_one(x): return x+1") + self.defect},
                       self.public, "xhigh_plus_tools")
        self.assertEqual(r.diagnostics["public_repro_checks"], ["assertion_on_public_target"])
        self.assertIn("def verify_bug():", r.content)
        self.assertNotIn("return x+1", r.content)
        self.assertFalse(engine._v4_repro_function(engine._python_blocks(evil)[0], ("add_one",)))

    def test_v4_renamed_check_param_and_trailing_blank_line_scan(self):
        renamed = py("def solve(): return sum(range(5))\ndef check(ans):\n    exp = 4*5//2\n    assert ans == exp")
        r = self.solve("math_logic", {"v4_math_fast_0": renamed, "v4_math_fast_1": self.short_b,
                                      "v4_math_format": "FINAL_ANSWER: 10"})
        self.assertEqual((r.content, r.early_exit_reason), ("FINAL_ANSWER: 10", "v4_math_checked_consensus"))
        prompt = "Head\n## Section 2\nRule X.\n" + "z" * 6500
        scan = trajectory("v4_long_scan_fwd", 'RULE: {"section": "2", "quote": "Rule X."}\nSCAN_COMPLETE.\n\n')
        rules, grounded = engine._v4_document_rules(prompt, [scan, scan])
        self.assertTrue(grounded)
        self.assertEqual(rules, [("2", "Rule X.")])

    @staticmethod
    def cut(branch, charge=700):
        return trajectory(branch, "", budget_charge_tokens=charge, aborted=True,
                          abort_reason="deadline_exceeded", infra_error="deadline_exceeded")

    def test_v4_deadline_submits_held_checked_value_instead_of_timing_out(self):
        r = self.solve("math_logic", dict(self.short_replies(), v4_math_fast_1="",
                                          v4_math_certify=self.cut("v4_math_certify")), deadline_s=80)
        self.assertEqual(r.content, "FINAL_ANSWER: 10")
        self.assertFalse(r.timed_out)
        self.assertIsNone(r.abort_reason)
        self.assertEqual(r.early_exit_reason, "v4_deadline_held_answer")
        self.assertEqual(r.diagnostics["v4_deadline_submit"]["stage"], "v4_math_certify")
        self.assertLess(self.client.calls["v4_math_certify"][1]["timeout"], 80 - engine._V4_SUBMIT_MARGIN_S)
        self.assertNotIn("timeout", self.client.calls["v4_math_fast_0"][1])
        self.assertEqual(r.diagnostics["charged_completion_tokens"], 702)
        self.assertNotIn("v4_math_recheck", self.client.calls)

    def test_v4_without_held_answer_keeps_hard_deadline_and_reports_timeout(self):
        for fast_0 in ("", self.short_a.replace("4 * (4 + 1) // 2", "11")):
            with self.subTest(fast_0=fast_0):
                r = self.solve("math_logic", dict(self.short_replies(), v4_math_fast_0=fast_0, v4_math_fast_1="",
                                                  v4_math_certify=self.cut("v4_math_certify")), deadline_s=80)
                self.assertTrue(r.timed_out)
                self.assertEqual((r.content, r.abort_reason), ("", "deadline_exceeded"))
                self.assertNotIn("timeout", self.client.calls["v4_math_certify"][1])

    def test_v4_conflicting_checked_values_are_never_held(self):
        other = py("def solve():\n    n = 4\n    return n * (n + 1) // 2 + 1\n\n"
                   "def check(answer):\n    assert answer == sum(range(1, 5)) + 1")
        r = self.solve("math_logic", dict(self.short_replies(), v4_math_fast_1=other,
                                          v4_math_certify=self.cut("v4_math_certify")), deadline_s=80)
        self.assertEqual([e["value"] for e in r.diagnostics["math_evidence"]], ["10", "11"])
        self.assertTrue(r.timed_out)
        self.assertEqual(r.content, "")

    def test_v4_no_time_left_skips_stage_and_submits_held_answer(self):
        r = self.solve("math_logic", dict(self.short_replies(), v4_math_fast_1=""), deadline_s=5)
        self.assertEqual(r.content, "FINAL_ANSWER: 10")
        self.assertFalse(r.timed_out)
        self.assertNotIn("v4_math_certify", self.client.calls)
        self.assertEqual(r.diagnostics["v4_deadline_submit"]["stage"], "v4_math_certify")

    def test_v4_budget_exhaustion_submits_held_checked_value(self):
        r = self.solve("math_logic", dict(self.short_replies(), v4_math_fast_1=""), cap=2)
        self.assertEqual(r.content, "FINAL_ANSWER: 10")
        self.assertTrue(r.diagnostics["budget_exhausted"])
        self.assertEqual(r.diagnostics["charged_completion_tokens"], 2)

    def test_v4_submission_window_never_applies_to_tool_control(self):
        result = engine.MaxRunResult(mode="xhigh_plus_tools", route="math_logic", content="", wall_s=0.,
                                     total_gen_tokens=0, total_reasoning_tokens=0, total_content_tokens=0,
                                     tool_calls=0)
        result.diagnostics["_best_fallback_content"] = "FINAL_ANSWER: 10"
        run = engine._V4Run(MockClient({}), result, time.monotonic() + 1, None, None)
        self.assertIsNone(run._v4_soft_window())
        result.mode = "max_v4"
        self.assertLess(run._v4_soft_window(), 0)

    def test_v4_open_deadline_submits_outline_when_deliverable_is_cut(self):
        replies = {
            "v4_open_calc": trajectory("v4_open_calc", "", budget_charge_tokens=2048),
            "v4_open_arch": trajectory("v4_open_arch", "Outline", budget_charge_tokens=2048),
            "v4_open_calc_fix": trajectory("v4_open_calc_fix", "", budget_charge_tokens=1400),
            "v4_open_deliver": self.cut("v4_open_deliver", 3000),
        }
        r = self.solve("open_long", replies, "Include a margin.", deadline_s=80)
        self.assertEqual(r.content, "Outline")
        self.assertFalse(r.timed_out)
        self.assertEqual(r.early_exit_reason, "v4_deadline_held_answer")

    def test_v4_consensus_accepts_one_capped_reply_but_not_loops_or_two_capped(self):
        def capped(branch, body, loop=False):
            tr = trajectory(branch, body, forced_think_close=True, loop_detected=loop)
            tr.finish_reason = "forced_close_stop"
            return tr
        cases = (
            ({"v4_math_fast_1": capped("v4_math_fast_1", self.short_b)}, "v4_math_checked_consensus"),
            ({"v4_math_fast_1": capped("v4_math_fast_1", self.short_b, loop=True)}, "v4_math_verified_certificate"),
            ({"v4_math_fast_0": capped("v4_math_fast_0", self.short_a),
              "v4_math_fast_1": capped("v4_math_fast_1", self.short_b)}, "v4_math_verified_certificate"),
        )
        for overrides, early in cases:
            with self.subTest(early=early, overrides=sorted(overrides)):
                replies = dict(self.short_replies(), v4_math_certify=self.short_cert, **overrides)
                r = self.solve("math_logic", replies)
                self.assertEqual(r.early_exit_reason, early)
                self.assertEqual(r.content, "FINAL_ANSWER: 10")
        truncated = capped("v4_math_fast_1", self.short_b)
        truncated.finish_reason = "forced_close_length"
        self.assertFalse(engine._v4_finished_answer(truncated))

    def test_v4_long_doc_cut_off_scan_keeps_verbatim_rules_but_requires_certificate(self):
        prompt, rule, replies = self.long_fixture()
        cut_scan = trajectory("v4_long_scan_rev", 'RULE: '+json.dumps({"section": 9, "quote": rule}))
        cut_scan.finish_reason = "forced_close_length"
        replies["v4_long_scan_rev"] = cut_scan
        replies["v4_long_certify"] = py(
            "def solve():\n"
            "    values = [int(line.split('｜')[1]) for line in PROBLEM_TEXT.splitlines() if line.startswith('Item｜')]\n"
            "    return sum(values), len(values)\n"
            "def certificate(answer):\n"
            "    return dict(method='substitution',derivation='sum',checks=[dict(kind='answer',"
            f"clauses=['Sum the lengths in the source.',{rule!r}],actual=answer,expected=sum([2,3]))])")
        r = self.solve("math_logic", replies, prompt)
        doc = r.diagnostics["long_document"]
        self.assertEqual((doc["scan_grounding"], doc["scans_grounded"]), ("partial", False))
        self.assertIn(rule, self.client.calls["v4_long_solve_0"][0])
        self.assertNotIn(prompt, self.client.calls["v4_long_solve_0"][0])
        self.assertEqual(self.client.worker_limits[0], 2)
        self.assertEqual(r.early_exit_reason, "v4_long_verified_certificate")
        self.assertEqual(r.content, "Section 9 applies.\nFINAL_ANSWER: 5")

    def test_v4_scan_grounding_levels(self):
        prompt, rule, replies = self.long_fixture()
        done = trajectory("a", 'RULE: '+json.dumps({"section": 9, "quote": rule})+"\nSCAN_COMPLETE")
        cut = trajectory("b", 'RULE: '+json.dumps({"section": 9, "quote": rule}))
        cut.finish_reason = "forced_close_length"
        invented = trajectory("c", 'RULE: {"section": 9, "quote": "invented rule"}')
        invented.finish_reason = "forced_close_length"
        empty = trajectory("d", "")
        for scans, level in (([done, done], "full"), ([done, cut], "partial"), ([cut, done], "partial"),
                             ([cut, cut], "none"), ([done, invented], "none"), ([done, empty], "partial")):
            with self.subTest(level=level, scans=[s.branch_id for s in scans]):
                rules, got = engine._v4_scan_grounding(prompt, scans)
                self.assertEqual(got, level)
                self.assertEqual(engine._v4_document_rules(prompt, scans)[1], level == "full")
        self.assertEqual(engine._v4_scan_grounding(prompt, [empty, empty]), ([], "none"))


class RaceMockClient(MockClient):
    """Completes branches in the listed order and honours early_stop_fn as generate_parallel_race does:
    once it returns True, unfinished branches come back cancelled and charged their whole allocation."""

    def __init__(self, replies, order=(), charge_full=False):
        super().__init__(replies)
        self.order, self.charge_full = list(order), charge_full
        self.cancelled, self.race_deadlines = [], []

    def generate_trajectory(self, messages, *, branch_id, **kwargs):
        tr = super().generate_trajectory(messages, branch_id=branch_id, **kwargs)
        if self.charge_full and not tr.aborted:
            tr.budget_charge_tokens = kwargs["max_tokens"]
        return tr

    def generate_parallel_race(self, specs, *, max_workers, early_stop_fn=None, cancel_event=None,
                               deadline_monotonic=None):
        ids = [s["kwargs"]["branch_id"] for s in specs]
        self.worker_limits.append(max_workers)
        self.batches.append((True, ids))
        self.race_deadlines.append(deadline_monotonic)
        rank = {branch: i for i, branch in enumerate(self.order)}
        results, stopped = [None] * len(specs), False
        for i in sorted(range(len(specs)), key=lambda i: rank.get(ids[i], len(rank) + i)):
            kwargs = dict(specs[i]["kwargs"], cancel_event=cancel_event)
            if deadline_monotonic is not None:
                own = kwargs.get("deadline_monotonic")
                kwargs["deadline_monotonic"] = deadline_monotonic if own is None else min(own, deadline_monotonic)
            if stopped:
                self.cancelled.append(ids[i])
                results[i] = trajectory(ids[i], "", aborted=True, abort_reason="sibling_early_exit",
                                        budget_charge_tokens=kwargs["max_tokens"])
                results[i].finish_reason = "cancelled"
                continue
            results[i] = self.generate_trajectory(specs[i]["messages"], **kwargs)
            stopped = bool(early_stop_fn and early_stop_fn(i, results[i], list(results)))
        return results


class V5Tests(unittest.TestCase):
    prompt = V4Tests.short_prompt
    short_a, short_b, short_cert = V4Tests.short_a, V4Tests.short_b, V4Tests.short_cert
    no_check = py("def solve():\n    return sum(range(1, 5))")
    math_branches = ("v5_math_deep", "v5_math_fast_0", "v5_math_fast_1")

    def solve(self, route, replies, prompt=None, *, order=(), cap=16384, charge_full=False, **kwargs):
        self.client = RaceMockClient(replies, order, charge_full)
        with patch.object(engine, "run_python_sandboxed", side_effect=local_sandbox):
            return engine.Qwen4MaxEngine(self.client).solve(
                prompt or self.prompt, mode="max_v5", route_override=route, max_tokens_cap=cap,
                enforce_budget_on_max=True, **kwargs)

    @staticmethod
    def cut(branch, body="", charge=700):
        return trajectory(branch, body, budget_charge_tokens=charge, aborted=True,
                          abort_reason="deadline_exceeded", infra_error="deadline_exceeded")

    def assert_bounded_calls(self, result, cap=16384):
        self.assertLessEqual(result.diagnostics["charged_completion_tokens"], cap)
        for branch, (_, kwargs) in self.client.calls.items():
            with self.subTest(branch=branch):
                self.assertIn(kwargs["reasoning_effort"], {"low", "high", "xhigh", "off"})
                self.assertIsNotNone(kwargs["reasoning_cap"])
                self.assertTrue(kwargs["enable_loop_guard"])
                self.assertTrue(kwargs["shadow_confidence"])
                self.assertTrue(kwargs.get("cache_prompt", True))
                self.assertLessEqual(kwargs["reasoning_cap"] + kwargs["answer_budget_on_force"], kwargs["max_tokens"])

    def test_v5_math_cross_check_submits_native_reply_and_cancels_the_rest(self):
        deep = "Adding gives ten.\nFINAL_ANSWER: 10"
        r = self.solve("math_logic", {"v5_math_deep": deep, "v5_math_fast_0": self.short_a},
                       order=self.math_branches)
        self.assertEqual((r.content, r.early_exit_reason), (deep, "v5_math_cross_checked"))
        self.assertEqual(self.client.cancelled, ["v5_math_fast_1"])
        self.assertEqual(r.tool_calls, 1)
        # The cancelled solver is still charged its whole share.
        self.assertEqual(r.diagnostics["charged_completion_tokens"], 1 + 1 + 2050)
        self.assertEqual(self.client.messages["v5_math_deep"], [{"role": "user", "content": self.prompt}])
        kwargs = self.client.calls["v5_math_deep"][1]
        self.assertEqual((kwargs["reasoning_effort"], kwargs["reasoning_cap"], kwargs["answer_budget_on_force"],
                          kwargs["max_tokens"]), ("xhigh", 5600, 1400, 7000))
        self.assertEqual(self.client.batches, [(True, list(self.math_branches))])
        self.assertEqual([e["kind"] for e in r.diagnostics["v5_evidence"]], ["reasoned", "checked"])
        self.assert_bounded_calls(r)

    def test_v5_math_program_consensus_stops_reasoner_and_shares_task_prefix(self):
        r = self.solve("math_logic", {"v5_math_fast_0": self.short_a, "v5_math_fast_1": self.short_b},
                       order=("v5_math_fast_0", "v5_math_fast_1"))
        self.assertEqual((r.content, r.early_exit_reason), ("FINAL_ANSWER: 10", "v5_math_checked_consensus"))
        self.assertEqual(self.client.cancelled, ["v5_math_deep"])
        self.assertEqual(set(self.client.calls), {"v5_math_fast_0", "v5_math_fast_1"})
        self.assertEqual(r.diagnostics["charged_completion_tokens"], 1 + 1 + 7000)
        fast0, fast1 = (self.client.messages[b] for b in ("v5_math_fast_0", "v5_math_fast_1"))
        self.assertEqual(fast0[:3], fast1[:3])
        self.assertEqual(fast0[0]["content"], engine._V5_SYSTEM)
        self.assertEqual(fast0[1], {"role": "user", "content": self.prompt})
        self.assertNotEqual(fast0[3], fast1[3])
        self.assert_bounded_calls(r)

    def test_v5_math_disagreement_escalates_to_certificate_with_all_evidence(self):
        replies = {"v5_math_deep": "I get eleven.\nFINAL_ANSWER: 11", "v5_math_fast_0": self.short_a,
                   "v5_math_fast_1": self.short_b, "v5_math_certify": self.short_cert}
        r = self.solve("math_logic", replies, order=self.math_branches)
        self.assertEqual(self.client.cancelled, [])
        self.assertEqual((r.content, r.early_exit_reason), ("FINAL_ANSWER: 10", "v5_math_verified_certificate"))
        certify = self.client.calls["v5_math_certify"][0]
        for item in ("independent full-effort solution", "FINAL_ANSWER: 11", "program and its execution",
                     "VERIFIED_RESULT: 10"):
            self.assertIn(item, certify)
        self.assertEqual(self.client.messages["v5_math_certify"][:3], self.client.messages["v5_math_fast_0"][:3])
        self.assertEqual([e["kind"] for e in r.diagnostics["v5_evidence"]],
                         ["reasoned", "checked", "checked", "certified"])
        self.assert_bounded_calls(r)

    def test_v5_math_judge_decides_only_with_a_clean_final_value(self):
        base = {"v5_math_deep": "Twelve.\nFINAL_ANSWER: 12", "v5_math_fast_0": self.short_a,
                "v5_math_fast_1": self.no_check, "v5_math_certify": "unknown", "v5_math_recheck": "unknown"}
        for judge, content, reason in (
                ("Re-read.\nFINAL_ANSWER: 12", "Re-read.\nFINAL_ANSWER: 12", "v5_math_judge"),
                ("FINAL_ANSWER: 12\nFINAL_ANSWER: 12", "FINAL_ANSWER: 12", "v5_math_judge"),
                ("I cannot decide.", "FINAL_ANSWER: 10", None)):
            with self.subTest(judge=judge):
                r = self.solve("math_logic", dict(base, v5_math_judge=judge))
                self.assertEqual((r.content, r.early_exit_reason), (content, reason))
                self.assertIn("FAILED CERTIFICATE", self.client.calls["v5_math_judge"][0])
                self.assertEqual(self.client.calls["v5_math_judge"][1]["reasoning_effort"], "high")
                self.assertEqual(r.tool_calls, 2)
                self.assert_bounded_calls(r)

    def test_v5_math_extrapolation_never_stops_early_and_requires_certificate(self):
        prompt = "Sum one through four. Give the closed-form total. FINAL_ANSWER:"
        replies = {"v5_math_deep": "FINAL_ANSWER: 10", "v5_math_fast_0": self.short_a,
                   "v5_math_fast_1": self.short_b, "v5_math_certify": self.short_cert}
        r = self.solve("math_logic", replies, prompt, order=self.math_branches)
        self.assertEqual(self.client.cancelled, [])
        self.assertEqual((r.content, r.early_exit_reason), ("FINAL_ANSWER: 10", "v5_math_verified_certificate"))
        self.assertIn("AGREED CANDIDATE (cross checked): 10", self.client.calls["v5_math_certify"][0])

    def test_v5_math_text_answers_cross_check(self):
        prompt = "Who comes first alphabetically among Bob, Alice and Carol? FINAL_ANSWER:"
        program = py("""def solve():
    people = ["Bob", "Alice", "Carol"]
    return sorted(people)[0]

def check(answer):
    people = ["Bob", "Alice", "Carol"]
    assert answer == min(people)""")
        replies = {"v5_math_deep": "Alphabetical order puts Alice first.\nFINAL_ANSWER: Alice",
                   "v5_math_fast_0": program}
        r = self.solve("math_logic", replies, prompt, order=self.math_branches)
        self.assertEqual((r.content, r.early_exit_reason), (replies["v5_math_deep"], "v5_math_cross_checked"))
        self.assertEqual(self.client.cancelled, ["v5_math_fast_1"])

    def test_v5_race_cut_submits_held_answer_or_times_out(self):
        replies = {"v5_math_deep": self.cut("v5_math_deep"), "v5_math_fast_0": self.short_a,
                   "v5_math_fast_1": self.no_check}
        r = self.solve("math_logic", replies, order=("v5_math_fast_0",), deadline_s=600)
        self.assertEqual((r.content, r.timed_out, r.abort_reason), ("FINAL_ANSWER: 10", False, None))
        self.assertEqual(r.early_exit_reason, "v5_deadline_held_answer")
        self.assertEqual(r.diagnostics["v5_deadline_submit"]["stage"], "v5_math_deep")
        deadline = self.client.race_deadlines[0]
        for branch in self.math_branches:
            self.assertAlmostEqual(self.client.calls[branch][1]["deadline_monotonic"],
                                   deadline - engine._V4_SUBMIT_MARGIN_S)
        r = self.solve("math_logic", {b: self.cut(b) for b in self.math_branches}, deadline_s=600)
        self.assertEqual((r.content, r.timed_out, r.infra_failed, r.abort_reason),
                         ("", True, False, "deadline_exceeded"))

    def test_v5_infra_error_stops_race_and_is_reported_as_infra_failure(self):
        failure = trajectory("v5_math_fast_0", "", aborted=True, abort_reason="transport_error",
                             infra_error="OSError: connection reset")
        r = self.solve("math_logic", {"v5_math_fast_0": failure}, order=("v5_math_fast_0",))
        self.assertEqual(self.client.cancelled, ["v5_math_deep", "v5_math_fast_1"])
        self.assertEqual((r.infra_failed, r.timed_out, r.abort_reason, r.content), (True, False, "transport_error", ""))

    def test_v5_budget_shares_never_exceed_cap_and_hold_answer_when_spent(self):
        replies = {"v5_math_deep": "FINAL_ANSWER: 12", "v5_math_fast_0": self.short_a, "v5_math_fast_1": self.no_check}
        r = self.solve("math_logic", replies, cap=2999, charge_full=True)
        allocations = [self.client.calls[b][1]["max_tokens"] for b in self.math_branches]
        self.assertEqual(allocations, engine._v5_shares([7000, 2050, 2050], 2999))
        self.assertLessEqual(sum(allocations), 2999)
        # The checked value outweighs the lone reasoned one; no certificate fits in the single token left.
        self.assertEqual(r.content, "FINAL_ANSWER: 10")
        self.assertNotIn("v5_math_certify", self.client.calls)
        self.assertEqual(r.diagnostics["charged_completion_tokens"], sum(allocations))
        self.assert_bounded_calls(r, 2999)

    def test_v5_long_doc_grounded_consensus_and_rejected_quote_requires_certificate(self):
        prompt, rule, v4 = V4Tests.long_fixture()
        close = prompt.splitlines()[0]
        cited = "Section 9 applies.\nFINAL_ANSWER: 5"
        replies = {"v5_long_solve_0": "RULE: " + json.dumps({"section": None, "quote": close}) + "\n"
                   + v4["v4_long_solve_0"],
                   "v5_long_solve_1": "RULE: " + json.dumps({"section": 9, "quote": rule}) + "\n"
                   + v4["v4_long_solve_1"],
                   "v5_long_format": cited}
        r = self.solve("math_logic", replies, prompt)
        self.assertEqual((r.content, r.early_exit_reason), (cited, "v5_long_checked_consensus"))
        self.assertEqual(r.tool_calls, 2)
        self.assertEqual(r.diagnostics["long_document"]["source_rules"],
                         [{"section": None, "quote": close}, {"section": "9", "quote": rule}])
        solve0, solve1 = (self.client.messages[f"v5_long_solve_{i}"] for i in range(2))
        self.assertEqual(solve0[:3], solve1[:3])
        self.assertEqual(solve0[1], {"role": "user", "content": prompt})
        certificate = py("""def solve():
    values = [int(ln.split('｜')[1]) for ln in PROBLEM_TEXT.splitlines() if ln.startswith('Item｜')]
    return sum(values), len(values)
def certificate(answer):
    values = [int(ln.split('｜')[1]) for ln in PROBLEM_TEXT.splitlines() if ln.startswith('Item｜')]
    return dict(method='enumeration', derivation='sum of the item lengths', checks=[
        dict(kind='answer', clauses=['Sum the lengths in the source.'], actual=answer, expected=sum(values))])""")
        invented = dict(replies, v5_long_certify=certificate, v5_long_solve_1=replies["v5_long_solve_1"].replace(
            rule, "An invented clause."))
        r = self.solve("math_logic", invented, prompt)
        self.assertEqual((r.content, r.early_exit_reason), (cited, "v5_long_verified_certificate"))
        self.assertEqual((r.diagnostics["long_document"]["rejected_quotes"],
                          r.diagnostics["long_document"]["grounded"]), (1, False))
        self.assertIn("CONTROLLING QUOTES", self.client.calls["v5_long_certify"][0])
        self.assert_bounded_calls(r)

    def test_v5_coding_races_native_reasoner_tests_and_alternative(self):
        prompt = "Return the square. Preserve inputs."
        tests = ("```python\ndef test_square(case=(100,2,3)):\n    \"\"\"Return the square.\"\"\"\n"
                 "    observed=f(case)\n    assert observed == case**2\n```")
        replies = {"v5_code_deep": "Use multiplication.\n" + py("def f(x): return x*x"), "v5_code_tests": tests,
                   "v5_code_alt": py("def f(x): return x+x"), "v3_test_spec_review": '{"approved":["test_square"]}'}
        r = self.solve("coding", replies, prompt)
        self.assertEqual(r.content, py("def f(x): return x*x"))
        self.assertEqual(self.client.batches[0], (True, ["v5_code_deep", "v5_code_tests", "v5_code_alt"]))
        self.assertEqual(self.client.worker_limits[0], 3)
        self.assertEqual(self.client.messages["v5_code_deep"], [{"role": "user", "content": prompt}])
        self.assertEqual(r.diagnostics["candidate_branch_ids"], ["v5_code_deep", "v5_code_alt"])
        self.assertNotIn("v5_code_repair_1", self.client.calls)
        self.assert_bounded_calls(r)

    def test_v5_audit_majority_stops_early_and_verifies_public_repro(self):
        witness, defect = V4Tests.witness, V4Tests.defect
        replies = {"v5_audit_r0": witness + defect, "v5_audit_r1": "Independent check.\n" + witness + defect}
        r = self.solve("audit", replies, V4Tests.public)
        self.assertEqual(self.client.cancelled, ["v5_audit_r2"])
        self.assertEqual((r.content, r.early_exit_reason), (witness + defect, "v5_audit_majority"))
        self.assertEqual(r.diagnostics["public_repro_checks"], ["assertion_on_public_target"])
        self.assertEqual(r.tool_calls, 1)
        self.assertEqual(self.client.messages["v5_audit_r0"], [{"role": "user", "content": V4Tests.public}])
        self.assert_bounded_calls(r)

    def test_v5_audit_split_goes_to_judge_and_keeps_best_review(self):
        prompt = "Audit the proof. End with FINAL_JSON:"
        a = 'Analysis A.\nFINAL_JSON: {"has_bugs":true,"bugs":[{"line":3}]}'
        b = 'Analysis B.\nFINAL_JSON: {"has_bugs":false,"bugs":[]}'
        judged = 'Judged.\nFINAL_JSON: {"has_bugs":false,"bugs":[]}'
        for judge, content in ((judged, judged), ("No verdict.", a)):
            with self.subTest(judge=judge):
                r = self.solve("audit", {"v5_audit_r0": a, "v5_audit_r1": b, "v5_audit_r2": "No verdict.",
                                         "v5_audit_judge": judge}, prompt)
                self.assertEqual(r.content, content)
                self.assertEqual(self.client.cancelled, [])
                text = self.client.calls["v5_audit_judge"][0]
                self.assertIn("Analysis A.", text)
                self.assertIn("Analysis B.", text)
                self.assert_bounded_calls(r)

    def test_v5_open_uses_verbatim_requirements_and_executed_calculations(self):
        prompt = "Design a cache service. Hard limit: memory under 512 MB. Answer in English."
        draft = "# Cache design\nMemory stays under 512 MB."
        replies = {"v5_open_requirements": "REQ: Hard limit: memory under 512 MB.\nREQ: An invented requirement.",
                   "v5_open_calc": py('import json\nprint("BUDGET:", json.dumps({"quantity": "memory", '
                                      '"unit": "MB", "value": 512}))'),
                   "v5_open_deliver": draft, "v5_open_remaining": '{"unmet": []}'}
        r = self.solve("open_long", replies, prompt)
        self.assertEqual(r.content, draft)
        self.assertEqual(r.diagnostics["open_requirements"], ["Hard limit: memory under 512 MB."])
        self.assertTrue(r.diagnostics["budget_check_ok"])
        deliver = self.client.messages["v5_open_deliver"][-1]["content"]
        self.assertIn("HARD REQUIREMENTS FROM THE TASK (verbatim):\n- Hard limit: memory under 512 MB.", deliver)
        self.assertIn('"quantity": "memory"', deliver)
        self.assertNotIn("invented", deliver)
        prefixes = [self.client.messages[b][:3] for b in
                    ("v5_open_requirements", "v5_open_calc", "v5_open_deliver", "v5_open_remaining")]
        self.assertTrue(all(prefix == prefixes[0] for prefix in prefixes))
        kwargs = self.client.calls["v5_open_deliver"][1]
        self.assertEqual(kwargs["reasoning_effort"], "high")
        self.assertLessEqual(kwargs["reasoning_cap"], 4000)
        self.assertEqual(self.client.calls["v5_open_remaining"][1]["timeout"], 75)
        self.assert_bounded_calls(r)

    def test_v5_open_cut_deliverable_submits_partial_text_or_times_out(self):
        prompt = "Design a cache service. Answer in English."
        partial = "# Partial design\nSection one."
        replies = {"v5_open_requirements": "", "v5_open_calc": "", "v5_open_calc_fix": "",
                   "v5_open_deliver": self.cut("v5_open_deliver", partial, 900)}
        r = self.solve("open_long", replies, prompt, deadline_s=600)
        self.assertEqual((r.content, r.timed_out, r.early_exit_reason), (partial, False, "v5_deadline_held_answer"))
        self.assertEqual(r.diagnostics["v5_partial_submission"], "v5_open_deliver")
        r = self.solve("open_long", dict(replies, v5_open_deliver=self.cut("v5_open_deliver")), prompt,
                       deadline_s=600)
        self.assertEqual((r.content, r.timed_out), ("", True))

    def test_v5_value_parsing_agreement_and_shares(self):
        self.assertEqual(engine._v5_value(" Alice "), "Alice")
        self.assertEqual(engine._v5_value('{"a": 1}'), '{"a":1}')
        for bad in (None, "", "unknown", "N/A", "two\nlines", "x" * 201, '"quoted"'):
            self.assertIsNone(engine._v5_value(bad), bad)
        self.assertEqual(engine._v5_final_value("Thus $\\boxed{\\frac{1}{2}}$ holds."), "\\frac{1}{2}")
        self.assertEqual(engine._v5_final_value("Work.\nFINAL_ANSWER: 7"), "7")
        self.assertIsNone(engine._v5_final_value("Unclosed \\boxed{4"))
        for a, b in (("1/2", "0.5"), ("\\frac{1}{2}", "1/2"), ("-\\frac{3}{4}", "-0.75"), ("1,000", "1000"),
                     ("10", "10.0"), ("Alice", "Alice")):
            self.assertTrue(engine._v5_same(a, b), (a, b))
        for a, b in (("Alice", "alice"), ("2", "3"), (None, "1"), ("1/0", "2/0")):
            self.assertFalse(engine._v5_same(a, b), (a, b))

        def checked(value, form="A", records=0):
            return dict(kind="checked", value=value, weight=2.0, form=form, records=records)

        def reasoned(value, kind="reasoned"):
            return dict(kind=kind, value=value, weight=engine._V5_EVIDENCE_WEIGHT[kind])

        agreement = engine._v5_agreement
        self.assertEqual(agreement([reasoned("10"), checked("10")]), ("10", "cross_checked"))
        self.assertEqual(agreement([reasoned("0.5", "reasoned_capped"), checked("1/2")]), ("1/2", "cross_checked"))
        self.assertEqual(agreement([checked("10"), checked("10", "B")]), ("10", "checked_consensus"))
        self.assertIsNone(agreement([checked("10"), checked("10")]))
        self.assertIsNone(agreement([checked("10", "A", 2), checked("10", "B", 3)]))
        self.assertIsNone(agreement([checked("10"), checked("10", "B"), reasoned("11")]))
        self.assertIsNone(agreement([checked("10"), checked("10", "B")], grounded=False))
        self.assertEqual(agreement([reasoned("10"), checked("10")], grounded=False), ("10", "cross_checked"))
        self.assertEqual(agreement([checked("9"), dict(kind="certified", value="10", weight=4.0)]),
                         ("10", "verified_certificate"))
        best = engine._v5_best
        self.assertEqual(best([reasoned("12"), checked("10")]), "10")
        self.assertEqual(best([reasoned("0.5"), checked("1/2")]), "1/2")
        self.assertEqual(best([reasoned("12"), reasoned("13")]), "12")
        self.assertIsNone(best([]))
        self.assertEqual(engine._v5_shares([7000, 2050, 2050], 16384), [7000, 2050, 2050])
        for asked, available in (([7000, 2050, 2050], 3000), ([5, 9], 2), ([4000, 1], 50)):
            shares = engine._v5_shares(asked, available)
            self.assertLessEqual(sum(shares), available)
            self.assertTrue(all(1 <= s <= a for s, a in zip(shares, asked)))
        self.assertEqual(engine._v5_split(7000, reasoning=5600, answer=1400), (5600, 1400))
        self.assertEqual(engine._v5_split(3500, reasoning=5600, answer=1400), (2800, 700))

    def test_v5_verdict_key_and_formatted_value(self):
        key = engine._v5_verdict_key
        a = key(trajectory("r", 'Reasoning A.\nFINAL_JSON: {"has_bugs":true,"bug_lines":[7,3],'
                                '"severity":"High","summary":"the loop bound is off by one"}'))
        b = key(trajectory("r", 'Other words.\nFINAL_JSON: {"has_bugs":true,"bug_lines":[3,7],'
                                '"severity":"high","summary":"wrong bound"}'))
        self.assertEqual(a, b)
        self.assertNotEqual(a, key(trajectory("r", 'FINAL_JSON: {"has_bugs":true,"bug_lines":[3],'
                                                   '"severity":"high","summary":"x"}')))
        capped = trajectory("r", 'FINAL_JSON: {"has_bugs":false}')
        capped.finish_reason = "length"
        self.assertIsNone(key(capped))
        self.assertIsNone(key(trajectory("r", "no final answer")))
        fmt = engine._v5_formatted_value
        marker = "Pick a name. FINAL_ANSWER:"
        self.assertTrue(fmt("Work.\nFINAL_ANSWER: Alice", marker, "Alice", []))
        self.assertFalse(fmt("FINAL_ANSWER: Alice\nFINAL_ANSWER: Alice", marker, "Alice", []))
        self.assertFalse(fmt("FINAL_ANSWER: 0.5", "Halve one. FINAL_ANSWER:", "1/2", []))
        self.assertTrue(fmt("So \\boxed{\\frac{1}{2}}.", "Halve one.", "1/2", []))

    @staticmethod
    def ledger(rules, n=240):
        """A long record-dominated source: n records in sections of eight, with rule lines placed in it."""
        lines, placed = ["Total the paid weight of all parcels. Cite controlling sections."], dict(rules)
        for i in range(n):
            if i % 8 == 0:
                lines.append(f"## Section {i // 8 + 1}")
                if i // 8 + 1 in placed:
                    lines.append(placed[i // 8 + 1])
            lines.append(f"Parcel {i:03d} | depot {'NS'[i % 2]} | class {'ab'[i % 3 % 2]} | weight {i % 9 + 1} kg.")
        return "\n".join(lines + ["End with FINAL_ANSWER: and the exact value."])

    def test_v5_digest_lists_every_rule_line_and_exact_record_counts(self):
        prompt = self.ledger({3: "Rule P. Parcels of class b are exempt.", 17: "Order Q. Depot S weights double."})
        text, sizes = engine._v5_digest(prompt)
        self.assertEqual(sizes, [240])
        self.assertIn("[section 3] Rule P. Parcels of class b are exempt.", text)
        self.assertIn("[section 17] Order Q. Depot S weights double.", text)
        self.assertIn("[no section] Total the paid weight", text)
        self.assertIn("'Parcel 000 | depot N | class a | weight 1 kg.'", text)
        self.assertNotIn("Parcel 100", text)
        self.assertIsNone(engine._v5_digest(self.prompt))
        self.assertIsNone(engine._v5_digest("Prose only. " * 800))
        self.assertTrue(engine._v5_count_plausible(280, [210, 70]))
        self.assertTrue(engine._v5_count_plausible(70, [210, 70]))
        self.assertFalse(engine._v5_count_plausible(279, [210, 70]))
        self.assertFalse(engine._v5_count_plausible(0, [210, 70]))

    def test_v5_long_doc_gives_digest_and_rejects_implausible_record_counts(self):
        prompt = self.ledger({3: "Rule P. Parcels of class b are exempt."})
        script = py("""import re
def solve():
    rows = re.findall(r'^Parcel (\\d+) \\| depot (\\w) \\| class (\\w) \\| weight (\\d+) kg\\.$', PROBLEM_TEXT, re.M)
    assert rows
    return sum(int(w) for _, _, c, w in rows if c == 'a'), len(rows)
def check(answer):
    assert answer == total_a
total_a = 0""")
        # The second program only reads the first 200 records: its count matches no format total.
        short = script.replace("assert rows", "rows = rows[:200]\n    assert rows")
        rule = "RULE: " + json.dumps({"section": 3, "quote": "Rule P. Parcels of class b are exempt."}) + "\n"
        replies = {"v5_long_solve_0": rule + script, "v5_long_solve_1": rule + short,
                   "v5_long_fix_1": rule + short, "v5_long_certify": "unknown", "v5_long_recheck": "unknown",
                   "v5_long_judge": "No decision."}
        with patch.object(engine, "_v4_math_runner", side_effect=lambda code, long_doc, certificate=False: (
                f"PROBLEM_TEXT = {prompt!r}\n" + code.replace("total_a = 0", "") +
                "\nvalue, count = solve()\nprint('PARSED_RECORDS:', count)\nprint('VERIFIED_RESULT:', value)")):
            r = self.solve("math_logic", replies, prompt)
        solve0 = self.client.messages["v5_long_solve_0"][-1]["content"]
        self.assertIn("DOCUMENT DIGEST", solve0)
        self.assertIn("[section 3] Rule P. Parcels of class b are exempt.", solve0)
        self.assertEqual(self.client.calls["v5_long_solve_0"][1]["reasoning_effort"], "high")
        self.assertEqual(self.client.calls["v5_long_solve_1"][1]["reasoning_effort"], "low")
        self.assertIn("v5_long_fix_1", self.client.calls)
        self.assertNotIn("v5_long_fix_0", self.client.calls)
        self.assertIn("PARSE CHECK FAILED", self.client.calls["v5_long_fix_1"][0])
        self.assertEqual(r.diagnostics["v5_digest_formats"], [240])
        records_ok = {e["source"]: e["records_ok"] for e in r.diagnostics["v5_evidence"]}
        self.assertEqual(records_ok, {"v5_long_solve_0": True, "v5_long_solve_1": False, "v5_long_fix_1": False})
        self.assertNotEqual(r.early_exit_reason, "v5_long_checked_consensus")
        self.assertIn("DOCUMENT DIGEST", self.client.calls["v5_long_certify"][0])

    def test_v5_coding_tie_prefers_native_depth_implementation(self):
        prompt = "Return the square. Preserve inputs."
        tests = ("```python\ndef test_square(case=(100,2,3)):\n    \"\"\"Return the square.\"\"\"\n"
                 "    observed=f(case)\n    assert observed == case**2\n```")
        replies = {"v5_code_deep": py("def f(x): return x*x"), "v5_code_tests": tests,
                   "v5_code_alt": (py("def f(x): return x**2"), 9.0),
                   "v3_test_spec_review": '{"approved":["test_square"]}'}
        r = self.solve("coding", replies, prompt)
        self.assertEqual(r.content, py("def f(x): return x*x"))
        self.assertEqual(r.diagnostics["selected_branch"], "v5_code_deep")

    def test_v5_mode_is_registered_and_unknown_modes_still_fail(self):
        with self.assertRaises(ValueError):
            engine.Qwen4MaxEngine(MockClient({})).solve("x", mode="max_v99")


class V6Tests(unittest.TestCase):
    prompt = V4Tests.short_prompt
    short_a, short_b, short_cert, no_check = V4Tests.short_a, V4Tests.short_b, V4Tests.short_cert, V5Tests.no_check
    square = "Return the square. Preserve inputs."
    max_budget = dict(cap=49152, deployment=True, deadline_s=1800)

    def solve(self, route, replies, prompt=None, *, order=(), cap=16384, charge_full=False, deployment=False,
              **kwargs):
        self.client = RaceMockClient(replies, order, charge_full)
        with patch.object(engine, "run_python_sandboxed", side_effect=local_sandbox):
            return engine.Qwen4MaxEngine(self.client).solve(
                prompt or self.prompt, mode="max_v6", route_override=route, max_tokens_cap=cap,
                enforce_budget_on_max=not deployment, **kwargs)

    def bounded(self, result, cap=16384):
        V5Tests.assert_bounded_calls(self, result, cap)

    def test_v6_fair_tier_keeps_v5_shape_for_agreeing_evidence(self):
        deep = "Adding gives ten.\nFINAL_ANSWER: 10"
        r = self.solve("math_logic", {"v6_math_deep": deep, "v5_math_fast_0": self.short_a},
                       order=("v6_math_deep", "v5_math_fast_0"), deadline_s=600)
        self.assertEqual((r.content, r.early_exit_reason), (deep, "v6_math_cross_checked"))
        self.assertEqual(r.diagnostics["v6_tier"], "fair")
        self.assertEqual(self.client.batches[0], (True, ["v6_math_deep", "v5_math_fast_0", "v5_math_fast_1"]))
        self.assertEqual(self.client.cancelled, ["v5_math_fast_1"])
        kwargs = self.client.calls["v6_math_deep"][1]
        self.assertEqual((kwargs["reasoning_effort"], kwargs["reasoning_cap"], kwargs["answer_budget_on_force"]),
                         ("xhigh", 5600, 1400))
        self.bounded(r)

    def test_v6_max_tier_budgets_itself_without_a_shared_cap_and_runs_two_reasoners(self):
        replies = {"v6_math_deep": "FINAL_ANSWER: 10", "v6_math_b_deep": "FINAL_ANSWER: 10",
                   "v5_math_fast_0": self.short_a}
        r = self.solve("math_logic", replies, order=("v6_math_deep", "v6_math_b_deep", "v5_math_fast_0"),
                       **self.max_budget)
        self.assertEqual((r.diagnostics["v6_tier"], r.diagnostics["v6_budget"]), ("max", 49152))
        self.assertEqual(r.early_exit_reason, "v6_math_cross_checked")
        self.assertEqual(self.client.batches[0][1], ["v6_math_deep", "v6_math_b_deep", "v5_math_fast_0",
                                                     "v5_math_fast_1"])
        self.assertEqual(self.client.worker_limits[0], 4)
        for branch in ("v6_math_deep", "v6_math_b_deep"):
            kwargs = self.client.calls[branch][1]
            self.assertEqual((kwargs["reasoning_effort"], kwargs["reasoning_cap"], kwargs["max_tokens"]),
                             ("xhigh", 10000, 12000))
        self.assertNotEqual(self.client.calls["v6_math_deep"][1]["seed"], self.client.calls["v6_math_b_deep"][1]["seed"])
        self.bounded(r, 49152)

    def test_v6_reflect_round_resolves_disagreement_and_supersedes_the_first_answer(self):
        revised = "Rechecked against the constraints: ten.\nFINAL_ANSWER: 10"
        replies = {"v6_math_deep": "I get eleven.\nFINAL_ANSWER: 11", "v5_math_fast_0": self.short_a,
                   "v5_math_fast_1": self.short_b, "v6_math_reflect0_deep": revised, "v6_math_certify0": "unknown"}
        r = self.solve("math_logic", replies)
        self.assertEqual((r.content, r.early_exit_reason), (revised, "v6_math_reflect_confirmed"))
        self.assertEqual(self.client.batches[1], (True, ["v6_math_reflect0_deep", "v6_math_certify0"]))
        messages = self.client.messages["v6_math_reflect0_deep"]
        self.assertEqual(messages[0], {"role": "user", "content": self.prompt})
        self.assertEqual(messages[1], {"role": "assistant", "content": "I get eleven.\nFINAL_ANSWER: 11"})
        for item in ("YOUR EARLIER REASONING", "private reasoning", "program and its execution", "VERIFIED_RESULT: 10",
                     "Never adopt a value only because a check reports it"):
            self.assertIn(item, messages[2]["content"])
        self.assertEqual(self.client.calls["v6_math_reflect0_deep"][1]["reasoning_effort"], "xhigh")
        self.assertEqual([e["kind"] for e in r.diagnostics["v5_evidence"]], ["checked", "checked", "reasoned_reflect"])
        self.bounded(r)

    def test_v6_certificate_decides_when_the_reasoner_keeps_its_answer(self):
        replies = {"v6_math_deep": "FINAL_ANSWER: 11", "v5_math_fast_0": self.short_a,
                   "v5_math_fast_1": self.no_check, "v6_math_reflect0_deep": "Still eleven.\nFINAL_ANSWER: 11",
                   "v6_math_certify0": self.short_cert}
        r = self.solve("math_logic", replies)
        self.assertEqual((r.content, r.early_exit_reason), ("FINAL_ANSWER: 10", "v6_math_verified_certificate"))
        self.assertTrue(r.diagnostics["certificates"][0]["verified"])
        kinds = [e["kind"] for e in r.diagnostics["v5_evidence"]]
        self.assertEqual(kinds.count("reasoned"), 0)
        self.assertIn("reasoned_reflect", kinds)

    def test_v6_extrapolation_needs_a_certificate_even_after_reflect_agreement(self):
        prompt = "Sum one through four. Give the closed-form total. FINAL_ANSWER:"
        replies = {"v6_math_deep": "FINAL_ANSWER: 11", "v5_math_fast_0": self.short_a, "v5_math_fast_1": self.short_b,
                   "v6_math_reflect0_deep": "FINAL_ANSWER: 10", "v6_math_certify0": "unknown",
                   "v6_math_reflect1_deep": "FINAL_ANSWER: 10", "v6_math_certify1": self.short_cert}
        r = self.solve("math_logic", replies, prompt)
        self.assertEqual((r.content, r.early_exit_reason), ("FINAL_ANSWER: 10", "v6_math_verified_certificate"))
        self.assertEqual(self.client.cancelled, [])
        self.assertIn("v6_math_reflect0_deep", self.client.messages["v6_math_reflect1_deep"][2]["content"])
        self.assertEqual(self.client.messages["v6_math_reflect1_deep"][1]["content"], "FINAL_ANSWER: 10")

    def test_v6_repair_rounds_follow_the_tier(self):
        tests = ("```python\ndef test_square(case=(100,2,3)):\n    \"\"\"Return the square.\"\"\"\n"
                 "    observed=f(case)\n    assert observed == case**2\n```")
        wrong = py("def f(x): return x+x")
        replies = {"v6_code_deep": wrong, "v6_code_b_deep": wrong, "v5_code_tests": tests, "v5_code_alt": wrong,
                   "v3_test_spec_review": '{"approved":["test_square"]}', "v5_code_repair_1": wrong,
                   "v5_code_repair_2": wrong, "v5_code_repair_3": py("def f(x): return x*x")}
        fair = self.solve("coding", replies, self.square)
        self.assertEqual(fair.content, wrong)
        self.assertNotIn("v5_code_repair_3", self.client.calls)
        self.assertNotIn("v6_code_b_deep", self.client.calls)
        deep = self.solve("coding", replies, self.square, **self.max_budget)
        self.assertEqual(deep.content, py("def f(x): return x*x"))
        self.assertIn("v6_code_b_deep", self.client.calls)
        self.bounded(deep, 49152)

    def test_native_high_arm_differs_from_native_only_in_effort(self):
        client = MockClient({"native_high": "FINAL_ANSWER: 10"})
        r = engine.Qwen4MaxEngine(client).solve(self.prompt, mode="native_high")
        kwargs = client.calls["native_high"][1]
        self.assertEqual(r.content, "FINAL_ANSWER: 10")
        self.assertEqual((kwargs["reasoning_effort"], kwargs["max_tokens"], kwargs["enable_loop_guard"],
                          kwargs["cache_prompt"]), ("high", 16384, False, False))
        self.assertEqual(client.messages["native_high"], [{"role": "user", "content": self.prompt}])

    def test_v6_long_doc_max_tier_adds_xhigh_solver_and_a_second_fix_round(self):
        prompt = V5Tests.ledger({3: "Rule P. Parcels of class b are exempt."})
        rule = "RULE: " + json.dumps({"section": 3, "quote": "Rule P. Parcels of class b are exempt."}) + "\n"
        full = py("""import re
def solve():
    rows = re.findall(r'^Parcel (\\d+) \\| depot (\\w) \\| class (\\w) \\| weight (\\d+) kg\\.$', PROBLEM_TEXT, re.M)
    assert rows
    return sum(int(w) for _, _, c, w in rows if c == 'a'), len(rows)
def check(answer):
    assert answer == total_a
total_a = 0""")
        short = full.replace("assert rows", "rows = rows[:200]\n    assert rows")
        other = full.replace("if c == 'a'", "if c != 'b'")
        total = sum(i % 9 + 1 for i in range(240) if "ab"[i % 3 % 2] == "a")
        cited = f"Section 3 applies.\nFINAL_ANSWER: {total}"
        replies = {"v5_long_solve_0": rule + full, "v5_long_solve_1": rule + short, "v5_long_solve_2": rule + full,
                   "v6_long_fix0_1": rule + short, "v6_long_fix1_1": rule + other, "v6_long_format": cited}
        with patch.object(engine, "_v4_math_runner", side_effect=lambda code, long_doc, certificate=False: (
                f"PROBLEM_TEXT = {prompt!r}\n" + code.replace("total_a = 0", "") +
                "\nvalue, count = solve()\nprint('PARSED_RECORDS:', count)\nprint('VERIFIED_RESULT:', value)")):
            r = self.solve("math_logic", replies, prompt, **self.max_budget)
        self.assertEqual((r.content, r.early_exit_reason), (cited, "v6_long_checked_consensus"))
        self.assertEqual([self.client.calls[f"v5_long_solve_{i}"][1]["reasoning_effort"] for i in range(3)],
                         ["high", "low", "xhigh"])
        self.assertEqual([b for _, b in self.client.batches[1:3]], [["v6_long_fix0_1"], ["v6_long_fix1_1"]])
        self.assertEqual(self.client.worker_limits[0], 1)
        self.assertIn("DOCUMENT DIGEST", self.client.messages["v5_long_solve_2"][-1]["content"])
        self.bounded(r, 49152)

    def test_v5_verdict_key_distinguishes_bug_labels_and_escalates_free_text_lists(self):
        key = engine._v5_verdict_key
        k_a = key(trajectory("r0", 'FINAL_JSON: {"has_bugs":true,"bugs":["tax_base","clamp"]}'))
        k_b = key(trajectory("r1", 'FINAL_JSON: {"has_bugs":true,"bugs":["CLAMP","tax_base"]}'))
        k_c = key(trajectory("r2", 'FINAL_JSON: {"has_bugs":true,"bugs":["wrong_a","wrong_b"]}'))
        self.assertEqual(k_a, k_b)
        self.assertNotEqual(k_a, k_c)
        # Non-empty dict/free-text defect lists must NOT collide by length alone.
        d0 = key(trajectory("r0", 'FINAL_JSON: {"has_bugs":true,"bugs":[{"issue":"step 3"}]}'))
        d1 = key(trajectory("r1", 'FINAL_JSON: {"has_bugs":true,"bugs":[{"issue":"step 9"}]}'))
        self.assertIsNone(d0)
        self.assertIsNone(d1)
        # Empty clean list still yields a valid comparable key.
        c0 = key(trajectory("r0", 'FINAL_JSON: {"has_bugs":false,"bugs":[]}'))
        c1 = key(trajectory("r1", 'FINAL_JSON: {"has_bugs":false,"bugs":[]}'))
        self.assertIsNotNone(c0)
        self.assertEqual(c0, c1)

    def test_v6_conclude_runs_judge_when_deep_and_checks_hold_no_answer(self):
        replies = {
            "v6_math_deep": "I am not sure yet.",
            "v5_math_fast_0": "no code",
            "v5_math_fast_1": "no code",
            "v6_math_reflect0_deep": "Still unsure.",
            "v6_math_certify0": "unknown",
            "v6_math_reflect1_deep": "Still unsure.",
            "v6_math_certify1": "unknown",
            "v6_math_judge": "Final synthesis.\nFINAL_ANSWER: 10",
        }
        r = self.solve("math_logic", replies)
        self.assertEqual((r.content, r.early_exit_reason), ("Final synthesis.\nFINAL_ANSWER: 10", "v6_math_judge"))
        self.assertIn("v6_math_judge", self.client.calls)

    def test_v6_ultra_tier_unleashes_math_caps_effort_loop_guard_and_solve_fallback(self):
        # Script with valid solve() but broken check(answer): ultra keeps strict consensus intact
        # while surfacing raw solve() output as diagnostic context for deep reflection.
        no_assert_script = py("def solve():\n    x = 41\n    return x * 2 + 1\ndef check(answer):\n    pass")
        cert_83 = py(
            "def solve():\n    x = 80\n    return x + 3\n"
            "def certificate(answer):\n"
            f"    return {{'method':'enumeration','derivation':'direct','checks':["
            f"{{'kind':'answer','clauses':[{self.prompt[:16]!r}],'actual':answer,'expected':83}}]}}"
        )
        replies = {
            "v6_math_deep": "First try.\nFINAL_ANSWER: 81",
            "v6_math_b_deep": "Second try.\nFINAL_ANSWER: 81",
            "v5_math_fast_0": no_assert_script,
            "v5_math_fast_1": "no code",
            "v6_math_reflect0_deep": "Re-examined after raw solve()=83.\nFINAL_ANSWER: 83",
            "v6_math_certify0": cert_83,
        }
        r = self.solve("math_logic", replies, cap=100000, deployment=True, deadline_s=None)
        self.assertEqual(r.diagnostics["v6_tier"], "ultra")
        self.assertIsNone(r.diagnostics["v6_budget"])
        self.assertEqual(r.early_exit_reason, "v6_math_verified_certificate")
        self.assertEqual(r.content, "Re-examined after raw solve()=83.\nFINAL_ANSWER: 83")
        deep_kw = self.client.calls["v6_math_deep"][1]
        self.assertEqual((deep_kw["reasoning_effort"], deep_kw["reasoning_cap"], deep_kw["max_tokens"],
                          deep_kw["enable_loop_guard"]), ("xhigh", None, 100000, False))
        fast_kw = self.client.calls["v5_math_fast_0"][1]
        self.assertEqual((fast_kw["reasoning_effort"], fast_kw["reasoning_cap"], fast_kw["max_tokens"]),
                         ("high", None, 100000))
        reflect_msg = self.client.messages["v6_math_reflect0_deep"][2]["content"]
        self.assertIn("RAW_SOLVE_RESULT: 83", reflect_msg)

    def test_v6_ultra_tier_pure_proof_synthesizes_directly(self):
        proof_prompt = "Prove that there are infinitely many primes of the form 4k + 3."
        long_proof = "Assume for contradiction finitely many primes p_1,...,p_m. " + ("Consider N = 4P - 1. " * 20)
        replies = {
            "v6_math_deep": long_proof,
            "v6_math_b_deep": long_proof + " Checked boundary case p=3.",
            "v5_math_fast_0": "Cannot encode pure proof.",
            "v5_math_fast_1": "Cannot encode pure proof.",
            "v6_math_proof_synth": "Complete verified proof: " + long_proof,
        }
        r = self.solve("math_logic", replies, prompt=proof_prompt, cap=100000, deployment=True, deadline_s=None)
        self.assertEqual(r.early_exit_reason, "v6_math_proof_synthesized")
        self.assertIn("v6_math_proof_synth", self.client.calls)
        self.assertNotIn("v6_math_certify0", self.client.calls)

    def test_v6_ultra_tier_svg_uses_large_budget_and_avoids_double_fence(self):
        prompt = "Build an inline <svg> animation using requestAnimationFrame with id='toggle-btn' and no external URLs."
        trunc_html = "```html\n<!DOCTYPE html><html><body><svg></svg>"
        good_html = "```html\n<!DOCTYPE html><html><body><svg></svg><button id='toggle-btn'></button><script>requestAnimationFrame(()=>{});</script></body></html>\n```"
        replies = {
            "max_svg_b0": trunc_html,
            "max_svg_b1": trunc_html,
            "max_svg_repair_1": good_html,
        }
        with patch.object(engine._SolveRun, "svg",
                          side_effect=lambda html, checks: {"passed": "</html>" in html, "score": 1.0 if "</html>" in html else 0.2,
                                                            "failed": [] if "</html>" in html else ["missing_html_end"], "details": {}}):
            r = self.solve("html_svg", replies, prompt=prompt, cap=100000, deployment=True, deadline_s=None)
        b0_kw = self.client.calls["max_svg_b0"][1]
        self.assertEqual((b0_kw["reasoning_effort"], b0_kw["reasoning_cap"], b0_kw["max_tokens"],
                          b0_kw["enable_loop_guard"]), ("xhigh", None, 100000, False))
        self.assertNotIn("```html\n```html", r.content)
        self.assertIn("</html>", r.content)

    def test_v6_ultra_tier_open_works_with_unconstrained_budget(self):
        replies = {
            "v5_open_requirements": "REQ: Provide a complete plan.",
            "v5_open_calc": "",
            "v5_open_calc_fix": "",
            "v5_open_deliver": "Complete high-depth engineering plan.",
            "v6_open_remaining": '{"unmet":[]}',
        }
        r = self.solve("open_long", replies, prompt="Provide a complete plan.", cap=100000, deployment=True, deadline_s=None)
        self.assertEqual(r.diagnostics["v6_tier"], "ultra")
        self.assertEqual(r.diagnostics["open_delivery_cap"], 40000)
        self.assertEqual(r.content, "Complete high-depth engineering plan.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
