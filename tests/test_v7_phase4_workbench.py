"""Phase 4-1: the full workbench - actions through HarnessCore, the live view, isolated previews and the model
runtime (load / release / safety stop), all on the scripted demo model."""
import http.client
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import workbench as workbench_cli  # noqa: E402
from src.backend.watchdog import MemorySnapshot  # noqa: E402
from src.harness.agent_loop import AgentConfig  # noqa: E402
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.live import LiveBoard  # noqa: E402
from src.harness.scheduler import MemoryGovernor, SlotScheduler  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.server.app import Workbench  # noqa: E402
from src.server.runtime import MemoryFeed, ModelRuntime, RuntimeLLM, RuntimeSettings, Started, url_launcher  # noqa: E402
from src.verifiers.sandbox import find_node_executable  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402
from tests import workbench_demo  # noqa: E402

FAST = {"delay": 0.0, "chunk_delay": 0.0, "content_delay": 0.0}


def quick_demo(body):
    reply = workbench_demo.respond(body)
    reply.update(FAST)
    return reply


class Bench:
    """A workbench with a core and runtime over the demo model, plus a small HTTP client."""

    def __init__(self, test, launcher=None, start=True, idle_timeout_s=None, parallel=4):
        self.tmp = tempfile.TemporaryDirectory()
        test.addCleanup(self.tmp.cleanup)
        self.fake = FakeLlamaServer(respond=quick_demo, n_slots=parallel).__enter__()
        test.addCleanup(self.fake.__exit__, None, None, None)
        self.store = SessionStore(Path(self.tmp.name) / "ws")
        self.runtime = ModelRuntime(RuntimeSettings(ctx_size=65536, parallel=parallel),
                                    launcher or url_launcher(self.fake.base_url, kind="demo"),
                                    log_dir=Path(self.tmp.name) / "logs", memory_probe=lambda: 50,
                                    idle_timeout_s=idle_timeout_s)
        self.core = HarnessCore(RuntimeLLM(self.runtime), self.store, scheduler=SlotScheduler(parallel, 65536))
        test.addCleanup(self.core.shutdown, 10)
        self.bench = Workbench(self.store, core=self.core, runtime=self.runtime).start()
        test.addCleanup(self.bench.stop)
        test.addCleanup(self.runtime.release, 10)
        self.host = f"127.0.0.1:{self.bench.port}"
        if start:
            self.runtime.start()
            assert self.runtime.wait_client(timeout=10) is not None

    def call(self, path, body=None, *, token=True, ctype="application/json", origin=None, raw=None, host=None,
             claimed_length=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.bench.port, timeout=15)
        headers = {"Host": host or self.host}
        if claimed_length is not None:
            headers["Content-Length"] = str(claimed_length)
        if token:
            headers["Authorization"] = f"Bearer {self.bench.token}"
        if origin:
            headers["Origin"] = origin
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        if data is not None and ctype:
            headers["Content-Type"] = ctype
        conn.request("GET" if data is None else "POST", path, body=data, headers=headers)
        res = conn.getresponse()
        payload = res.read()
        conn.close()
        try:
            return res, json.loads(payload)
        except ValueError:
            return res, payload

    def wait_done(self, sid, timeout=60):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rows = {r["id"]: r for r in self.call("/api/sessions")[1]}
            if not rows[sid]["live"] and rows[sid]["status"] not in ("running", "idle"):
                return rows[sid]
            time.sleep(0.2)
        raise AssertionError("session did not finish")


class ActionGuardTests(unittest.TestCase):
    def setUp(self):
        self.b = Bench(self)

    def test_actions_need_token_json_and_same_origin(self):
        res, _ = self.b.call("/api/sessions", {"mode": "quick"}, token=False)
        self.assertEqual(res.status, 401)
        res, _ = self.b.call("/api/sessions", raw=b"mode=quick", ctype="application/x-www-form-urlencoded")
        self.assertEqual(res.status, 415, "a plain HTML form post can never act")
        res, _ = self.b.call("/api/sessions", raw=b"mode=quick", ctype="text/plain")
        self.assertEqual(res.status, 415)
        res, _ = self.b.call("/api/sessions", {"mode": "quick"}, origin="https://evil.example")
        self.assertEqual(res.status, 403)
        res, _ = self.b.call("/api/sessions", {"mode": "quick"}, host="evil.example")
        self.assertEqual(res.status, 403)
        res, _ = self.b.call("/api/sessions", raw=b"{}", claimed_length=2 * 1024 * 1024 + 1)
        self.assertEqual(res.status, 413)
        res, _ = self.b.call("/api/sessions", raw=b"[1, 2]")
        self.assertEqual(res.status, 400)
        res, body = self.b.call("/api/sessions", {"mode": "nonsense"})
        self.assertEqual(res.status, 400)
        self.assertEqual(self.b.store.list(), [], "nothing was created by any refused request")

    def test_long_messages_fit_the_http_limit_and_keep_a_per_message_limit(self):
        self.b.fake.respond = lambda _body: {"content": "Received"}
        sid = self.b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        route = f"/api/sessions/{sid}/message"
        response, body = self.b.call(route, {"text": "x" * 350001})
        self.assertEqual(response.status, 400)
        self.assertIn("message longer than 350000", body["error"])
        text = "文" * 270000  # JSON-escaped by the HTTP test client, over the old 1 MiB limit.
        response, body = self.b.call(route, {"text": text, "effort": "off"})
        self.assertEqual((response.status, body["accepted"]), (202, True))
        events = self.b.call(f"/api/sessions/{sid}/events")[1]
        self.assertEqual(next(e["text"] for e in events if e["type"] == "user_message"), text)

    def test_page_scripts_never_inject_text_as_html(self):
        for name in ("app.js", "md.js"):
            script = (ROOT / "web" / name).read_text()
            for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(",
                              "new Function", ".href =", "setAttribute(\"href\""):
                self.assertNotIn(forbidden, script, f"{name}: {forbidden}")
        for path in ("/md.js", "/favicon.svg"):
            res, _ = self.b.call(path, token=False)
            self.assertEqual(res.status, 200, path)


class SessionFlowTests(unittest.TestCase):
    def setUp(self):
        self.b = Bench(self)

    def test_offline_chat_reserves_answer_space_and_compacts_before_request(self):
        self.b.core.solo_config = AgentConfig(compact_at_tokens=11000)
        self.b.fake.respond = lambda _body: {"content": "Ledger answer"}
        sid = self.b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        route = f"/api/sessions/{sid}"
        prompts = ("First input " + "x" * 22000, "Second input " + "y" * 19000)
        client = self.b.core.llm
        with mock.patch.object(client, "generate_trajectory", wraps=client.generate_trajectory) as generate:
            for text in prompts:
                self.assertEqual(self.b.call(route + "/message", {"text": text, "effort": "xhigh"})[0].status, 202)
                self.assertEqual(self.b.wait_done(sid)["status"], "done")
        first, second = generate.call_args_list
        self.assertEqual(first.args[0][1]["content"], prompts[0])
        self.assertEqual(second.kwargs["reasoning_effort"], "xhigh")
        self.assertEqual(second.kwargs["reasoning_cap"], 6144)
        self.assertEqual(second.kwargs["answer_budget_on_force"], 2048)
        self.assertEqual([m["role"] for m in second.args[0]], ["system", "user", "assistant", "user"])
        self.assertEqual(second.args[0][-2]["content"], "Ledger answer")
        self.assertEqual(second.args[0][-1]["content"], prompts[1])
        events = self.b.call(route + "/events")[1]
        replacement, = [e for e in events if e["type"] == "messages_replaced"]
        self.assertEqual(replacement["messages"], second.args[0])
        self.assertLess(replacement["seq"], [e for e in events if e["type"] == "model_turn"][-1]["seq"])

    def test_web_chat_compacts_long_history_without_referencing_file_tools(self):
        self.b.core.solo_config = AgentConfig(compact_at_tokens=11000)
        self.b.fake.respond = lambda _body: {"content": "Web ledger"}
        sid = self.b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        route = f"/api/sessions/{sid}"
        prompts = ("First web doc " + "a" * 22000, "Second web doc " + "b" * 19000)
        for text in prompts:
            self.assertEqual(self.b.call(route + "/message", {"text": text, "effort": "low", "web_search": True})[0].status, 202)
            self.assertEqual(self.b.wait_done(sid)["status"], "done")
        reqs = [r["body"] for r in self.b.fake.requests if r["path"].startswith("/v1/chat")]
        self.assertEqual([m["role"] for m in reqs[-1]["messages"]], ["system", "user", "assistant", "user"])
        self.assertNotIn("_inputs/", reqs[-1]["messages"][1]["content"])
        self.assertNotIn("saved to", reqs[-1]["messages"][1]["content"])
        self.assertEqual(self.b.call(route + "/files")[1], [])
        self.assertEqual(reqs[-1]["messages"][2]["content"], "Web ledger")

    def test_work_exposes_assembly_and_visual_tools_without_launching_the_browser(self):
        self.b.fake.respond = lambda _body: {"content": "Done"}
        sid = self.b.call("/api/sessions", {"mode": "solo"})[1]["id"]
        with mock.patch("src.verifiers.browser_capture.capture_html") as capture:
            self.assertEqual(self.b.call(f"/api/sessions/{sid}/message", {"text": "Work", "effort": "off"})[0].status, 202)
            self.assertEqual(self.b.wait_done(sid)["status"], "done")
        capture.assert_not_called()
        body, = [r["body"] for r in self.b.fake.requests if r["path"].startswith("/v1/chat")]
        names = [tool["function"]["name"] for tool in body["tools"]]
        for name in ("check_visual", "assemble_files"):
            self.assertEqual(names.count(name), 1)

    def test_solo_run_end_to_end(self):
        res, meta = self.b.call("/api/sessions", {"mode": "solo"})
        self.assertEqual(res.status, 201)
        sid = meta["id"]
        res, body = self.b.call(f"/api/sessions/{sid}/message", {"text": "写一个斐波那契函数并测试"})
        self.assertEqual((res.status, body["accepted"]), (202, True))
        res, body = self.b.call(f"/api/sessions/{sid}/message", {"text": "again"})
        self.assertEqual(res.status, 400, "a second message while working is refused")
        row = self.b.wait_done(sid)
        self.assertEqual(row["status"], "done")
        files = {f["path"] for f in self.b.call(f"/api/sessions/{sid}/files")[1]}
        self.assertEqual(files, {"fib.py", "test_fib.py"})
        events = self.b.call(f"/api/sessions/{sid}/events")[1]
        answer = [e for e in events if e["type"] == "answer"][-1]
        self.assertIn("run_tests test_fib.py: ok", answer["ledger"], "the host really ran the tests")
        live = self.b.call(f"/api/sessions/{sid}/live")[1]
        self.assertFalse(live["live"])
        self.assertEqual(live["agents"], {}, "finished runs release live buffers")
        turns = [e for e in events if e["type"] == "model_turn"]
        self.assertGreaterEqual(len(turns), 5)
        self.assertTrue(all(0 <= e["ttft_s"] <= e["wall_s"] for e in turns))

    def test_ultra_team_run_end_to_end(self):
        sid = self.b.call("/api/sessions", {"mode": "ultra"})[1]["id"]
        self.b.call(f"/api/sessions/{sid}/message", {"text": "做一个番茄钟网页"})
        self.assertEqual(self.b.wait_done(sid, 120)["status"], "done")
        events = self.b.call(f"/api/sessions/{sid}/events")[1]
        answer = [e for e in events if e["type"] == "answer"][-1]
        self.assertEqual(answer["team"], ["page", "timer"])
        reports = {e["member"]: e["report"] for e in events if e["type"] == "member_report"}
        self.assertTrue(all(c["ok"] for r in reports.values() for c in r["host_checks"]))
        live = self.b.call(f"/api/sessions/{sid}/live")[1]
        self.assertEqual(live["agents"], {}, "also releases the child agents' buffers")

    def test_ultra_dispatch_runs_in_order_with_one_shared_slot(self):
        bench = Bench(self, parallel=1)
        sid = bench.call("/api/sessions", {"mode": "ultra"})[1]["id"]
        route = f"/api/sessions/{sid}"
        self.assertEqual(bench.call(route + "/message", {"text": "做一个番茄钟网页"})[0].status, 202)
        self.assertEqual(bench.wait_done(sid)["status"], "done")
        events = bench.call(route + "/events")[1]
        self.assertEqual(next(e["team"] for e in events if e["type"] == "answer"), ["page", "timer"])
        self.assertTrue(any(e.get("event") == "slot_shared" for e in events))
        self.assertEqual({r["body"]["id_slot"] for r in bench.fake.requests}, {0})

    def test_message_accepts_require_team_flag(self):
        sid = self.b.call("/api/sessions", {"mode": "ultra"})[1]["id"]
        res, body = self.b.call(f"/api/sessions/{sid}/message", {"text": "做一个番茄钟网页", "require_team": True})
        self.assertEqual((res.status, body["accepted"]), (202, True))
        self.assertEqual(self.b.wait_done(sid, 120)["status"], "done")
        events = self.b.call(f"/api/sessions/{sid}/events")[1]
        user_ev = [e for e in events if e["type"] == "user_message"][-1]
        self.assertTrue(user_ev.get("require_team"))

    def test_message_effort_reaches_the_model_and_is_recorded(self):
        def efforts():
            return [((r["body"].get("chat_template_kwargs") or {}).get("reasoning_effort"),
                     (r["body"].get("chat_template_kwargs") or {}).get("enable_thinking"))
                    for r in self.b.fake.requests if r["path"].endswith("/chat/completions")]
        sid = self.b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        res, _ = self.b.call(f"/api/sessions/{sid}/message", {"text": "hi", "effort": "turbo"})
        self.assertEqual(res.status, 400, "unknown effort levels are refused")
        res, _ = self.b.call(f"/api/sessions/{sid}/message", {"text": "hi", "effort": "medium"})
        self.assertEqual(res.status, 400, "medium does not exist on this model")
        before = len(efforts())
        res, body = self.b.call(f"/api/sessions/{sid}/message", {"text": "三种模式有什么区别？", "effort": "off"})
        self.assertEqual((res.status, body["accepted"]), (202, True))
        self.assertEqual(self.b.wait_done(sid)["status"], "done")
        self.assertEqual(efforts()[before:], [("off", False)], "off also switches thinking off in the template")
        user_ev = [e for e in self.b.call(f"/api/sessions/{sid}/events")[1] if e["type"] == "user_message"][-1]
        self.assertEqual(user_ev.get("effort"), "off")
        before = len(efforts())
        self.b.call(f"/api/sessions/{sid}/message", {"text": "再说一遍"})
        self.assertEqual(self.b.wait_done(sid)["status"], "done")
        self.assertEqual(efforts()[before:], [("high", None)], "no pick: the mode's default")

    def test_solo_effort_applies_to_every_turn(self):
        sid = self.b.call("/api/sessions", {"mode": "solo"})[1]["id"]
        self.b.call(f"/api/sessions/{sid}/message", {"text": "写一个斐波那契函数并测试", "effort": "low"})
        self.assertEqual(self.b.wait_done(sid)["status"], "done")
        sent = {(r["body"].get("chat_template_kwargs") or {}).get("reasoning_effort")
                for r in self.b.fake.requests if r["path"].endswith("/chat/completions")}
        self.assertEqual(sent, {"low"})

    def test_mode_rename_delete_restore_and_controls(self):
        sid = self.b.call("/api/sessions", {"mode": "ultra"})[1]["id"]
        res, meta = self.b.call(f"/api/sessions/{sid}/mode", {"mode": "quick"})
        self.assertEqual((res.status, meta["mode"]), (200, "quick"), "the mode can change before the first message")
        res, _ = self.b.call(f"/api/sessions/{sid}/stop", {})
        self.assertEqual(res.status, 400, "nothing to stop")
        self.b.call(f"/api/sessions/{sid}/message", {"text": "三种模式有什么区别？"})
        self.b.wait_done(sid)
        res, body = self.b.call(f"/api/sessions/{sid}/mode", {"mode": "ultra"})
        self.assertEqual(res.status, 400)
        self.assertIn("fixed", body["error"])
        res, meta = self.b.call(f"/api/sessions/{sid}/rename", {"title": "  我的问题  "})
        self.assertEqual(meta["title"], "我的问题")
        self.assertEqual(self.b.call(f"/api/sessions/{sid}/rename", {"title": " "})[0].status, 400)
        res, body = self.b.call(f"/api/sessions/{sid}/delete", {})
        self.assertEqual(res.status, 200)
        self.assertEqual(self.b.call("/api/sessions")[1], [])
        self.assertEqual(self.b.call("/api/trash")[1], [body["trash_entry"]])
        res, restored = self.b.call("/api/trash/restore", {"entry": body["trash_entry"]})
        self.assertEqual(restored["id"], sid)
        self.assertEqual([r["title"] for r in self.b.call("/api/sessions")[1]], ["我的问题"])

    def test_stop_ends_a_running_session(self):
        slow = dict(FAST, delay=0.4, chunk_delay=0.05)
        self.b.fake.respond = lambda body: dict(workbench_demo.respond(body), **slow)
        sid = self.b.call("/api/sessions", {"mode": "solo"})[1]["id"]
        self.b.call(f"/api/sessions/{sid}/message", {"text": "go"})
        end = time.monotonic() + 10
        while time.monotonic() < end and not self.b.call(f"/api/sessions/{sid}/live")[1]["agents"]:
            time.sleep(0.05)
        live = self.b.call(f"/api/sessions/{sid}/live")[1]
        self.assertTrue(live["live"])
        self.assertTrue(live["agents"]["solo"]["active"], "the live board shows the call in flight")
        self.assertEqual(self.b.call(f"/api/sessions/{sid}/stop", {})[0].status, 200)
        self.assertEqual(self.b.wait_done(sid, 20)["status"], "stopped")


class SideQuestionTests(unittest.TestCase):
    def setUp(self):
        self.b = Bench(self)
        self.sid = self.b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        self.path = f"/api/sessions/{self.sid}/btw"

    def start(self, text):
        res, body = self.b.call(self.path, {"text": text})
        self.assertEqual(res.status, 202, body)
        return f'{self.path}/{body["id"]}'

    def until(self, check):
        end = time.monotonic() + 5
        while time.monotonic() < end:
            value = check()
            if value:
                return value
            time.sleep(0.02)
        self.fail("timed out waiting for side-question progress")

    def test_running_main_gets_read_only_snapshot_and_stays_running(self):
        started, finish = threading.Event(), threading.Event()
        self.addCleanup(finish.set)
        session = self.b.core._session(self.sid)
        session.append("user_message", agent="host", text="Earlier request")
        session.append("answer", agent="quick", text="Earlier reply")
        session.append("todo", agent="quick", items=[{"text": "Check launch", "status": "working"}])
        attack = ("write_file", json.dumps({"path": "unexpected.txt", "content": "changed"}))

        def reply(body):
            if body["messages"][-1]["content"] == "Main request still running":
                started.set()
                finish.wait(10)
                return {"content": "Main reply"}
            return {"content": "Side reply", "tool_calls": [attack]}

        self.b.fake.respond = reply
        self.b.core._web_tool_factory = mock.Mock(side_effect=AssertionError("web tools touched"))
        self.assertEqual(self.b.call(f"/api/sessions/{self.sid}/message", {"text": "Main request still running"})[0].status, 202)
        self.assertTrue(started.wait(5))
        self.b.core.live.progress(self.sid, "quick", {"reasoning_delta": "Hidden reasoning marker",
                                                      "content_delta": "Visible update", "content_tokens": 1})
        before = session.events_path.read_bytes()
        meta_before = session.meta_path.read_bytes()
        path = self.start("How far along?")
        result = self.until(lambda: (row := self.b.call(path)[1])["status"] == "done" and row)
        self.assertEqual(result["answer"], "Side reply")
        self.assertTrue(self.b.core.is_live(self.sid))
        self.assertEqual(session.events_path.read_bytes(), before)
        self.assertEqual(session.meta_path.read_bytes(), meta_before)
        self.assertEqual(session.workspace.files(), [])
        self.assertEqual(set(self.b.call(f"/api/sessions/{self.sid}/live")[1]["agents"]), {"quick"})
        main, side = [r["body"] for r in self.b.fake.requests if r["path"].endswith("/chat/completions")]
        self.assertNotEqual(main["id_slot"], side["id_slot"])
        self.assertEqual(side["chat_template_kwargs"]["reasoning_effort"], "low")
        self.assertFalse(side["cache_prompt"])
        self.assertNotIn("tools", side)
        self.b.core._web_tool_factory.assert_not_called()
        prompt = side["messages"][-1]["content"]
        for expected in ("Earlier request", "Earlier reply", "Check launch", "Main request still running",
                         "Visible update", "How far along?"):
            self.assertIn(expected, prompt)
        self.assertNotIn("Hidden reasoning marker", prompt)
        other = self.b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        self.assertEqual(self.b.call(path.replace(self.sid, other))[0].status, 404)
        self.assertEqual(self.b.call(path + "/cancel", {})[0].status, 200)
        self.assertEqual(self.b.call(path)[0].status, 404)
        finish.set()
        self.assertEqual(self.b.wait_done(self.sid)["status"], "done")

    def test_side_question_keeps_the_previous_reply_and_the_end_of_a_long_input(self):
        session = self.b.core._session(self.sid)
        session.append("user_message", agent="host", text="Earlier user request")
        session.append("answer", agent="quick", text="Prior complete reply: cobalt-17")
        session.append("user_message", agent="host", text="First clause\n" + "甲" * 270000 + "\nLast clause")
        self.b.runtime.wait_client(timeout=1).native_text_reasoning = True
        self.b.fake.respond = lambda _: {"reasoning": "considering the clause", "content": "cobalt-17"}
        path = self.start("What was the previous result?")
        result = self.until(lambda: (row := self.b.call(path)[1])["status"] == "done" and row)
        self.assertEqual(result["answer"], "cobalt-17")
        req, = self.b.fake.requests
        prompt = req["body"]["messages"][-1]["content"]
        for expected in ("Earlier user request", "Prior complete reply: cobalt-17", "First clause", "Last clause"):
            self.assertIn(expected, prompt)
        self.assertLess(len(prompt), 4250)
        self.assertEqual(req["body"]["reasoning_budget_tokens"], 768)
        self.assertEqual(req["body"]["max_tokens"], 1536)

    def test_invalid_requests_never_reach_the_model(self):
        for data in ({}, {"text": []}, {"text": " \n"}, {"text": "a" * 4001}, {"text": "\ud800"},
                     {"text": "question", "web_search": True}, {"text": "question", "effort": "xhigh"}):
            with self.subTest(data=repr(data)[:60]):
                self.assertEqual(self.b.call(self.path, data)[0].status, 400)
        self.assertEqual(self.b.call(self.path.replace(self.sid, "missing"), {"text": "hi"})[0].status, 400)
        self.assertEqual(self.b.call(self.path, {"text": "hi"}, token=False)[0].status, 401)
        self.assertEqual(self.b.call(self.path, {"text": "hi"}, origin="https://evil.example")[0].status, 403)
        self.assertEqual(self.b.call(self.path + "/bad-id")[0].status, 404)
        self.assertFalse(self.b.core.btw.busy)
        self.assertEqual(self.b.fake.requests, [])

    def test_queue_prioritizes_side_question_and_can_cancel_before_start(self):
        scheduler = self.b.core.scheduler
        session = self.b.core._session(self.sid)
        session.append("user_message", agent="host", text="Before enqueue")
        occupied = [scheduler.acquire(f"occupied-{i}", 1) for i in range(4)]
        for lease in occupied:
            self.addCleanup(scheduler.release, lease)
        low_cancel = threading.Event()
        self.addCleanup(low_cancel.set)
        acquired = []

        def background():
            lease = scheduler.acquire("background", 1, kind="sub", cancel=low_cancel,
                                      deadline=time.monotonic() + 5)
            if lease:
                acquired.append("background")
                scheduler.release(lease)

        thread = threading.Thread(target=background, daemon=True)
        thread.start()
        self.until(lambda: scheduler.snapshot()["waiting"] == 1)
        cancelled = self.start("Never sent")
        pending = self.start("Priority question")
        session.append("answer", agent="quick", text="After enqueue")
        self.until(lambda: scheduler.snapshot()["waiting"] == 3)
        self.assertEqual(self.b.call(cancelled + "/cancel", {})[0].status, 200)
        self.assertEqual(self.b.call(cancelled)[0].status, 404)
        self.until(lambda: scheduler.snapshot()["waiting"] == 2)
        self.assertEqual(self.b.call(pending)[1]["status"], "queued")
        self.assertEqual(self.b.fake.requests, [])

        def reply(body):
            acquired.append("side")
            return {"content": "Priority answer"}

        self.b.fake.respond = reply
        scheduler.release(occupied[0])
        self.until(lambda: self.b.call(pending)[1]["status"] == "done")
        thread.join(5)
        self.assertEqual(acquired, ["side", "background"])
        chat = next(r["body"] for r in self.b.fake.requests if r["path"].endswith("/chat/completions"))
        self.assertIn("Before enqueue", chat["messages"][-1]["content"])
        self.assertNotIn("After enqueue", chat["messages"][-1]["content"])

    def test_poll_shows_partial_answer_and_cancel_only_frees_that_call(self):
        long_reply = "Slow answer, still writing. " * 20
        self.b.fake.respond = lambda body: (
            {"content": long_reply, "content_delay": 0.05}
            if body["messages"][-1]["content"].endswith("Slow question") else {"content": "Second answer"}
        )
        slow = self.start("Slow question")
        partial = self.until(lambda: (row := self.b.call(slow)[1])["status"] == "writing" and row)
        self.assertTrue(long_reply.startswith(partial["answer"]))
        self.assertLess(len(partial["answer"]), len(long_reply))
        second = self.start("Second question")
        self.assertEqual(self.b.call(slow + "/cancel", {})[0].status, 200)
        self.assertEqual(self.b.call(slow + "/cancel", {})[0].status, 200, "cancel is safe to retry")
        self.assertEqual(self.b.call(slow)[0].status, 404)
        result = self.until(lambda: (row := self.b.call(second)[1])["status"] == "done" and row)
        self.assertEqual(result["answer"], "Second answer")
        self.until(lambda: not self.b.core.btw.busy)
        self.assertEqual(self.b.core.scheduler.snapshot()["busy"], [])

    def test_delete_clears_queued_running_and_finished_side_questions(self):
        self.b.fake.respond = lambda body: (
            {"content": "Still writing. " * 40, "content_delay": 0.05}
            if body["messages"][-1]["content"].endswith("Slow question") else {"content": "Complete reply"}
        )
        done = self.start("Finished question")
        self.until(lambda: self.b.call(done)[1]["status"] == "done")
        other = self.b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        other_path = f"/api/sessions/{other}/btw"
        body = self.b.call(other_path, {"text": "Independent question"})[1]
        other_result = f'{other_path}/{body["id"]}'
        self.until(lambda: self.b.call(other_result)[1]["status"] == "done")
        running = self.start("Slow question")
        self.until(lambda: self.b.call(running)[1]["status"] == "writing")
        scheduler = self.b.core.scheduler
        for i in range(3):
            lease = scheduler.acquire(f"held-{i}", 1, deadline=time.monotonic() + 1)
            self.assertIsNotNone(lease)
            self.addCleanup(scheduler.release, lease)
        queued = self.start("Never started")
        self.until(lambda: scheduler.snapshot()["waiting"] == 1)

        res, body = self.b.call(f"/api/sessions/{self.sid}/delete", {})
        self.assertEqual(res.status, 200, body)
        for url in (done, running, queued):
            self.assertEqual(self.b.call(url)[0].status, 404)
        self.assertEqual(self.b.call(other_result)[1]["answer"], "Complete reply")
        self.until(lambda: not self.b.core.btw.busy)
        self.assertEqual(scheduler.snapshot()["waiting"], 0)
        self.assertEqual(len(scheduler.snapshot()["busy"]), 3)
        self.assertEqual(self.b.call(self.path, {"text": "After delete"})[0].status, 400)
        self.assertEqual(self.b.call("/api/trash/restore", {"entry": body["trash_entry"]})[0].status, 200)
        self.assertEqual(self.b.call(done)[0].status, 404)

    def test_five_slots_borrow_a_worker_slot_without_taking_its_affinity(self):
        bench = Bench(self, parallel=5)
        sid = bench.call("/api/sessions", {"mode": "ultra"})[1]["id"]
        path = f"/api/sessions/{sid}/btw"
        scheduler = bench.core.scheduler
        main = f"{sid}:main"
        main_slot = scheduler.reserve(main)
        held = [scheduler.acquire(main, 1, kind="main")]
        held.extend(scheduler.acquire(f"{sid}:sub{i}", 1, kind="sub") for i in range(4))
        for lease in held:
            self.addCleanup(scheduler.release, lease)
        self.assertEqual(len(scheduler.snapshot()["busy"]), 5)

        def ask():
            res, body = bench.call(path, {"text": "How is it going?"})
            self.assertEqual(res.status, 202, body)
            return f'{path}/{body["id"]}'

        first = ask()
        self.until(lambda: scheduler.snapshot()["waiting"] == 1)
        self.assertEqual(bench.call(first)[1]["status"], "queued")
        self.assertEqual(bench.fake.requests, [])
        borrowed = held[3]
        scheduler.release(borrowed)
        self.until(lambda: bench.call(first)[1]["status"] == "done")
        for lease in held[1:]:
            scheduler.release(lease)
        second = ask()
        self.until(lambda: bench.call(second)[1]["status"] == "done")
        self.assertEqual(scheduler.snapshot()["busy"], [main_slot])
        self.assertEqual([r["body"]["id_slot"] for r in bench.fake.requests], [borrowed.slot, borrowed.slot])

        # The two questions use the same displaced slot, and its usual owner can still return there.
        scheduler.release(held[0])
        scheduler.release_session(sid)
        for original in held[1:]:
            returning = scheduler.acquire(original.key, 1, kind="sub", deadline=time.monotonic() + 1)
            self.assertIsNotNone(returning)
            self.assertEqual(returning.slot, original.slot)
            scheduler.release(returning)


class SlashComposerTests(unittest.TestCase):
    def test_keyboard_routes_side_question_without_stopping_the_main_task(self):
        # Run the workbench's own event handlers with a small DOM stand-in, without starting a browser or model.
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
function node(hidden = false) {
  const classes = new Set(hidden ? ["hidden"] : []);
  return {
    value: "", textContent: "", style: {}, dataset: {}, children: [], listeners: {}, attrs: {},
    classList: {
      contains: (key) => classes.has(key),
      add: (key) => classes.add(key),
      remove: (key) => classes.delete(key),
      toggle: (key, force) => force ? classes.add(key) : classes.delete(key),
    },
    addEventListener(key, handler) { this.listeners[key] = handler; },
    setAttribute(key, value) { this.attrs[key] = value; },
    removeAttribute(key) { delete this.attrs[key]; },
    replaceChildren(...children) { this.children = children; },
    append(...children) { this.children.push(...children); },
    click() { this.listeners.click(event()); },
    focus() {}, scrollIntoView() {}, setSelectionRange() {},
  };
}
function event(key) { return { key, preventDefault() {}, stopPropagation() {} }; }
const nodes = new Map();
const document = Object.assign(node(), {
  getElementById(id) {
    if (!nodes.has(id)) {
      const element = node(["slash-menu", "btw-card", "dialog"].includes(id));
      element.focus = () => { this.activeElement = element; };
      nodes.set(id, element);
    }
    return nodes.get(id);
  },
  querySelectorAll() { return []; },
  createElement: () => node(), createElementNS: () => node(),
});
const requests = [];
const polls = [];
const timers = new Set();
let acceptSide;
let acceptMain;
const sideId = "a".repeat(32);
const context = vm.createContext({
  document, window: node(), location: { hash: "" }, URLSearchParams,
  setTimeout(handler) { timers.add(handler); return handler; },
  clearTimeout(handler) { timers.delete(handler); },
  fetch: async (path, options) => {
    requests.push([path, options.body ? JSON.parse(options.body) : null]);
    if (path.endsWith("/btw")) return new Promise((resolve) => {
      acceptSide = () => resolve({ ok: true, json: async () => ({ id: sideId }) });
    });
    if (path.endsWith("/message")) return new Promise((resolve) => {
      acceptMain = () => resolve({ ok: true, json: async () => ({ accepted: true }) });
    });
    if (path.endsWith("/" + sideId)) {
      assert(polls.length, "unexpected extra poll");
      const result = polls.shift();
      return { ok: true, json: async () => result };
    }
    return { ok: true, json: async () => ({}) };
  },
});
const app = fs.readFileSync("web/app.js", "utf8");
vm.runInContext(app.slice(0, app.lastIndexOf('if (store.get("team") === "off") state.composerMode')), context);
vm.runInContext('state.current = "session"; state.live = true; renderEffortButton = () => {}; toast = () => {};', context);
const input = document.getElementById("input");
const menu = document.getElementById("slash-menu");
const card = document.getElementById("btw-card");
function type(value) { input.value = value; input.listeners.input(event()); }
function key(key) { input.listeners.keydown(event(key)); }
function escape() { document.listeners.keydown(event("Escape")); }
const flush = () => new Promise((resolve) => setImmediate(resolve));
async function verify() {
  input.focus();
  type("/");
  assert.equal(menu.children.length, 6);
  key("ArrowDown");
  assert.equal(input.attrs["aria-activedescendant"], "slash-new");
  key("ArrowUp");
  assert.equal(input.attrs["aria-activedescendant"], "slash-btw");
  escape();
  assert(menu.classList.contains("hidden"));
  assert.equal(requests.length, 0);
  type("/bw");
  assert.equal(menu.children.length, 1);
  key("Tab");
  assert.equal(input.value, "/btw ");
  type("/btw What is running?");
  escape();
  assert.equal(requests.length, 0, "escape while drafting a side question must leave the main task alone");
  key("Enter");
  assert(!card.classList.contains("hidden"));
  assert.deepEqual(requests, [["/api/sessions/session/btw", { text: "What is running?" }]]);
  // Close before POST returns. Once the ID arrives, cancel that request without polling it.
  escape();
  assert(card.classList.contains("hidden"));
  assert.equal(card.children.length, 0);
  acceptSide();
  await flush();
  assert.deepEqual(requests[1], ["/api/sessions/session/btw/" + sideId + "/cancel", {}]);
  assert.equal(requests.length, 2);

  for (const status of ["done", "failed"]) {
    type("/btw Check terminal polling");
    key("Enter");
    polls.push({ status: "writing", answer: "Partial" },
               { status, answer: "Final answer", error: status === "failed" ? "Timed out" : null });
    acceptSide();
    await flush();
    assert.equal(card.children[1].children[1].textContent, "Partial");
    assert.equal(timers.size, 1);
    const [poll] = timers;
    timers.delete(poll);
    poll();
    await flush();
    assert.equal(polls.length, 0);
    assert.equal(timers.size, 0, status + " must stop polling");
    assert.equal(card.children[1].children[1].textContent, "Final answer");
    assert.equal(card.children[1].children[2].textContent, status === "failed" ? "Timed out" : "");
    escape();
    assert(card.classList.contains("hidden"));
    assert.equal(requests.at(-1)[0], "/api/sessions/session/btw/" + sideId + "/cancel");
  }

  const count = requests.length;
  type("Regular draft");
  key("Enter");
  assert.equal(requests.length, count);
  type("/stop");
  key("Enter");
  assert.deepEqual(requests[count], ["/api/sessions/session/stop", {}]);
  vm.runInContext(`state.live = false; state.meta = {mode: "quick"};
    pollLive = () => {}; refreshSessions = () => {}; refreshStatus = () => {};`, context);
  type("Start this work");
  key("Enter");
  const draft = "/btw Draft typed while the main task was starting";
  type(draft);
  acceptMain();
  await flush();
  assert.equal(input.value, draft);
  assert(vm.runInContext("state.live", context));
}
verify().catch((error) => { console.error(error); process.exitCode = 1; });
"""
        node = find_node_executable()
        if node is None:
            self.skipTest("Node is not installed in a supported system location")
        result = subprocess.run([node, "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.b = Bench(self)
        self.session = self.b.store.create("p", "solo")
        self.session.workspace.write_text("index.html", "<h1 id=x>hi</h1><script>fetch('/api/sessions')</script>")
        self.session.workspace.write_text("notes.txt", "plain")
        self.addCleanup(self.session.close)

    def test_preview_is_sandboxed_short_lived_and_html_only(self):
        res, body = self.b.call(f"/api/sessions/{self.session.id}/preview", {"path": "index.html"})
        self.assertEqual(res.status, 200)
        url = body["url"]
        res, page = self.b.call(url, token=False)
        self.assertEqual(res.status, 200)
        self.assertIn(b"<h1 id=x>", page)
        csp = res.getheader("Content-Security-Policy")
        self.assertTrue(csp.startswith("sandbox allow-scripts"), "opaque origin: no access to the workbench")
        self.assertNotIn("allow-same-origin", csp)
        self.assertIn("default-src 'none'", csp)
        self.assertNotIn("connect-src", csp, "no network at all (connect falls back to default-src 'none')")
        self.assertTrue(csp.endswith("frame-ancestors " + " ".join(sorted(self.b.bench.allowed_origins))),
                        "only the workbench page itself may frame a preview")
        self.assertIsNone(res.getheader("Set-Cookie"))
        res, _ = self.b.call(url, token=False, host="evil.example")
        self.assertEqual(res.status, 403, "rebinding guard applies to previews too")
        for bad in ("notes.txt", "../session.json", "/etc/hosts", "missing.html"):
            res, _ = self.b.call(f"/api/sessions/{self.session.id}/preview", {"path": bad})
            self.assertEqual(res.status, 400, bad)
        res, _ = self.b.call("/preview/" + "A" * 32, token=False)
        self.assertEqual(res.status, 404, "unknown capability")
        cap = url.rsplit("/", 1)[1]
        with self.b.bench._preview_lock:
            sid, rel, _ = self.b.bench._previews[cap]
            self.b.bench._previews[cap] = (sid, rel, time.time() - 1)
        self.assertEqual(self.b.call(url, token=False)[0].status, 404, "expired capability")

    def test_page_csp_allows_framing_only_this_server(self):
        res, _ = self.b.call("/", token=False)
        csp = res.getheader("Content-Security-Policy")
        self.assertIn("frame-src 'self'", csp)
        self.assertIn("frame-ancestors 'none'", csp)


class IdleAutoReleaseTests(unittest.TestCase):
    def test_idle_auto_release_fires_and_message_reloads(self):
        b = Bench(self, start=True, idle_timeout_s=0.25)
        end = time.monotonic() + 5.0
        while time.monotonic() < end and b.runtime.state != "offline":
            time.sleep(0.05)
        status = b.call("/api/status")[1]["model"]
        self.assertEqual(status["state"], "offline")
        self.assertIn("auto-released", status["detail"])
        # Sending a new message after idle auto-release reloads the model automatically
        sid = b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        res, _ = b.call(f"/api/sessions/{sid}/message", {"text": "hi"})
        self.assertEqual(res.status, 202)
        self.assertEqual(b.wait_done(sid)["status"], "done")
        self.assertEqual(b.call("/api/status")[1]["model"]["state"], "ready")

    def test_busy_session_prevents_idle_release_until_finished(self):
        b = Bench(self, start=True, idle_timeout_s=0.25)
        b.fake.respond = lambda body: dict(quick_demo(body), delay=0.7)
        sid = b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        b.call(f"/api/sessions/{sid}/message", {"text": "hi"})
        time.sleep(0.45)
        self.assertEqual(b.call("/api/status")[1]["model"]["state"], "ready",
                         "active session must not be unloaded mid-run")
        self.assertEqual(b.wait_done(sid)["status"], "done")
        end = time.monotonic() + 5.0
        while time.monotonic() < end and b.runtime.state != "offline":
            time.sleep(0.05)
        self.assertEqual(b.runtime.state, "offline")

    def test_model_settings_updates_and_validates_idle_minutes(self):
        b = Bench(self, start=True)
        res, body = b.call("/api/model/settings", {"idle_unload_minutes": 30})
        self.assertEqual(res.status, 200)
        self.assertEqual(body["idle_unload_minutes"], 30)
        res, body = b.call("/api/model/settings", {"idle_unload_minutes": 0})
        self.assertEqual(res.status, 200)
        self.assertEqual(body["idle_unload_minutes"], 0)
        self.assertIsNone(body["idle_remaining_s"])
        for bad in ({}, {"idle_unload_minutes": -1}, {"idle_unload_minutes": 9999},
                    {"idle_unload_minutes": "15"}, {"idle_unload_minutes": True}):
            res, _ = b.call("/api/model/settings", bad)
            self.assertEqual(res.status, 400, bad)


class RuntimeTests(unittest.TestCase):
    def test_startup_memory_sample_preserves_pressure_and_original_timestamp(self):
        taken = time.monotonic()
        sample = MemorySnapshot(time.time(), 20, 0, 0, None, "", "", sampled_monotonic=taken, pressure_level=4)
        monitor = mock.Mock()
        feed = MemoryFeed(monitor, initial=sample)
        gear = MemoryGovernor(feed.sample)
        self.assertEqual(feed.sample()[:2], (20, taken))
        self.assertEqual(gear.limit(), (0, "memory pressure critical"))
        with mock.patch("src.harness.scheduler.time.monotonic", return_value=taken + gear.stale_s + 1):
            self.assertEqual(gear.limit(), (0, "no fresh memory reading"))
        monitor.drain_samples.assert_not_called()

    def test_runtime_defaults_enable_lossless_ngram_spec(self):
        settings = RuntimeSettings()
        self.assertEqual(settings.profile, "balanced")
        self.assertEqual(settings.spec_type, "ngram-mod")
        self.assertEqual(settings.public()["spec_type"], "ngram-mod")

    def test_profile_switch_offline_and_live_reconfigures_scheduler_and_guards_ultra_max(self):
        b = Bench(self, start=False)
        res, body = b.call("/api/model/profile", {"profile": "turbo"})
        self.assertEqual(res.status, 200)
        self.assertEqual(body["state"], "offline")
        self.assertEqual(body["settings"]["profile"], "turbo")
        self.assertEqual(body["settings"]["parallel"], 2)
        self.assertEqual(body["settings"]["ctx_size"], 131072)
        self.assertEqual(body["settings"]["spec_type"], "draft-dflash2")
        self.assertEqual(body["settings"]["spec_draft_n_max"], 2)
        self.assertEqual(b.core.scheduler.n_slots, 2)
        self.assertEqual(b.core.scheduler.ctx_total, 131072)
        self.assertEqual(b.core.solo_config.compact_at_tokens, 75000)

        # Max needs 5 slots: the engine moves to Balanced by itself instead of refusing the message.
        quick_sid = b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        res, body = b.call(f"/api/sessions/{quick_sid}/message", {"text": "hi", "effort": "max"})
        self.assertEqual(res.status, 202)
        self.assertEqual(body["profile_switch"]["to"], "balanced")
        self.assertEqual(b.wait_done(quick_sid)["status"], "done")
        self.assertEqual(b.runtime.settings.profile, "balanced")
        self.assertEqual(b.core.scheduler.n_slots, 5)

        # A plain chat stays where it is (no reload, nothing re-read).
        res, body = b.call(f"/api/sessions/{quick_sid}/message", {"text": "hi", "effort": "low"})
        self.assertEqual(res.status, 202)
        self.assertNotIn("profile_switch", body)
        self.assertEqual(b.wait_done(quick_sid)["status"], "done")

        # New solo work goes to Turbo while the chat is short.
        solo_sid = b.call("/api/sessions", {"mode": "solo"})[1]["id"]
        res, body = b.call(f"/api/sessions/{solo_sid}/message", {"text": "write hello.py", "effort": "low"})
        self.assertEqual(res.status, 202)
        self.assertEqual(body["profile_switch"], {"from": "balanced", "to": "turbo",
                                                  "reason": "solo work runs fastest in Turbo"})
        b.wait_done(solo_sid)
        self.assertEqual(b.runtime.state, "ready")
        self.assertEqual(b.core.scheduler.n_slots, 2)

        # Switching back to balanced while ready triggers in-place reload and restores 5 slots / 196K
        res, body = b.call("/api/model/profile", {"profile": "balanced"})
        self.assertIn(res.status, (200, 202))
        end = time.monotonic() + 5.0
        while time.monotonic() < end and b.runtime.state != "ready":
            time.sleep(0.05)
        self.assertEqual(b.runtime.state, "ready")
        st = b.call("/api/status")[1]["model"]["settings"]
        self.assertEqual((st["profile"], st["parallel"], st["ctx_size"], st["spec_type"]),
                         ("balanced", 5, 196608, "ngram-mod"))
        self.assertEqual(b.core.scheduler.n_slots, 5)
        self.assertEqual(b.core.solo_config.compact_at_tokens, 115000)

    def test_profile_switch_rejects_invalid_and_busy(self):
        b = Bench(self, start=True)
        res, _ = b.call("/api/model/profile", {})
        self.assertEqual(res.status, 400)
        res, _ = b.call("/api/model/profile", {"profile": "ludicrous"})
        self.assertEqual(res.status, 400)
        b.fake.respond = lambda body: dict(workbench_demo.respond(body), delay=0.5, chunk_delay=0.05)
        sid = b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        b.call(f"/api/sessions/{sid}/message", {"text": "hi"})
        res, body = b.call("/api/model/profile", {"profile": "turbo"})
        self.assertEqual(res.status, 409)
        self.assertIn("finish or stop", body["error"])
        self.assertEqual(b.wait_done(sid)["status"], "done")

    def test_side_question_does_not_load_an_offline_model(self):
        b = Bench(self, start=False)
        sid = b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        res, body = b.call(f"/api/sessions/{sid}/btw", {"text": "hi"})
        self.assertEqual(res.status, 409)
        self.assertIn("Load the model", body["error"])
        self.assertEqual(b.runtime.state, "offline")
        self.assertFalse(b.core.btw.busy)

    def test_side_question_timeout_includes_model_startup(self):
        finish = threading.Event()

        @contextmanager
        def slow_start(settings, log_dir):
            finish.wait(10)
            yield Started(llm=None)

        b = Bench(self, launcher=slow_start, start=False)
        self.addCleanup(finish.set)
        sid = b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        b.runtime.start()
        with mock.patch("src.harness.btw.QUESTION_TIMEOUT_S", 0.1):
            path = f"/api/sessions/{sid}/btw"
            res, body = b.call(path, {"text": "hi"})
        self.assertEqual(res.status, 202)
        path += "/" + body["id"]
        end = time.monotonic() + 3
        while time.monotonic() < end:
            row = b.call(path)[1]
            if row["status"] == "failed":
                break
            time.sleep(0.02)
        self.assertEqual(row["status"], "failed")
        self.assertIn("timed out", row["error"])
        self.assertFalse(b.core.btw.busy)
        self.assertEqual(b.runtime.state, "starting")

    def test_message_while_offline_loads_the_model_then_release(self):
        b = Bench(self, start=False)
        self.assertEqual(b.call("/api/status")[1]["model"]["state"], "offline")
        sid = b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        b.call(f"/api/sessions/{sid}/message", {"text": "hi"})
        self.assertEqual(b.wait_done(sid)["status"], "done", "sending a message loaded the model on demand")
        self.assertEqual(b.call("/api/status")[1]["model"]["state"], "ready")
        res, body = b.call("/api/model/release", {})
        self.assertEqual(res.status, 202)
        end = time.monotonic() + 10
        while time.monotonic() < end and b.runtime.state != "offline":
            time.sleep(0.05)
        self.assertEqual(b.runtime.state, "offline")

    def test_failed_load_fails_the_run_cleanly(self):
        @contextmanager
        def broken(settings, log_dir):
            raise RuntimeError("LM Studio is busy")
            yield
        b = Bench(self, launcher=broken, start=False)
        sid = b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        b.call(f"/api/sessions/{sid}/message", {"text": "hi"})
        self.assertEqual(b.wait_done(sid)["status"], "failed")
        finished = [e for e in b.call(f"/api/sessions/{sid}/events")[1] if e["type"] == "run_finished"][-1]
        self.assertIn("failed to load", finished["error"])
        model = b.call("/api/status")[1]["model"]
        self.assertEqual(model["state"], "error")
        self.assertIn("LM Studio is busy", model["detail"])

    def test_safety_stop_stops_runs_and_needs_an_explicit_reload(self):
        abort = threading.Event()
        holder = {}

        @contextmanager
        def guarded(settings, log_dir):
            holder["fake"] = fake = FakeLlamaServer(respond=lambda body: dict(workbench_demo.respond(body), delay=0.3,
                                                                                chunk_delay=0.05)).__enter__()
            try:
                from src.core.deepconf import DeepConfClient
                yield Started(llm=DeepConfClient(fake.base_url, {}, abort), abort=abort,
                              error=lambda: "SAFETY ABORT: free memory 7%")
            finally:
                fake.__exit__(None, None, None)
        b = Bench(self, launcher=guarded)
        sid = b.call("/api/sessions", {"mode": "solo"})[1]["id"]
        b.call(f"/api/sessions/{sid}/message", {"text": "go"})
        time.sleep(0.5)
        abort.set()  # the watchdog trips
        self.assertIn(b.wait_done(sid, 20)["status"], ("stopped", "failed"))
        end = time.monotonic() + 10
        while time.monotonic() < end and b.runtime.state != "safety_stopped":
            time.sleep(0.05)
        model = b.call("/api/status")[1]["model"]
        self.assertEqual(model["state"], "safety_stopped")
        self.assertIn("7%", model["detail"])
        sid2 = b.call("/api/sessions", {"mode": "quick"})[1]["id"]
        res, body = b.call(f"/api/sessions/{sid2}/message", {"text": "hi"})
        self.assertEqual(res.status, 409, "after a safety stop the model never reloads by itself")
        self.assertEqual(b.runtime.state, "safety_stopped")

    def test_release_refuses_while_sessions_work_unless_forced(self):
        b = Bench(self)
        b.fake.respond = lambda body: dict(workbench_demo.respond(body), delay=0.5, chunk_delay=0.05)
        sid = b.call("/api/sessions", {"mode": "solo"})[1]["id"]
        b.call(f"/api/sessions/{sid}/message", {"text": "go"})
        res, body = b.call("/api/model/release", {})
        self.assertEqual(res.status, 409)
        res, body = b.call("/api/model/release", {"force": True})
        self.assertEqual(res.status, 202)
        self.assertEqual(b.wait_done(sid, 20)["status"], "stopped")
        end = time.monotonic() + 20
        while time.monotonic() < end and b.runtime.state != "offline":
            time.sleep(0.05)
        self.assertEqual(b.runtime.state, "offline")

    def test_read_only_workbench_still_refuses_actions(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        bench = Workbench(SessionStore(Path(tmp.name) / "ws")).start()
        self.addCleanup(bench.stop)
        conn = http.client.HTTPConnection("127.0.0.1", bench.port, timeout=5)
        conn.request("POST", "/api/sessions", body=b"{}", headers={
            "Host": f"127.0.0.1:{bench.port}", "Authorization": f"Bearer {bench.token}",
            "Content-Type": "application/json"})
        self.assertEqual(conn.getresponse().status, 405)
        conn.close()


class LiveBoardTests(unittest.TestCase):
    def test_board_tracks_phase_tokens_and_tail(self):
        board = LiveBoard()
        board.begin("s", "main", prompt_estimate=12000)
        self.assertEqual(board.snapshot("s")["agents"]["main"]["phase"], "reading")
        board.progress("s", "main", {"phase": "chat", "reasoning_delta": "想一想", "reasoning_tokens": 3})
        snap = board.snapshot("s")["agents"]["main"]
        self.assertEqual((snap["phase"], snap["reasoning_tail"], snap["active"]), ("thinking", "想一想", True))
        board.progress("s", "main", {"phase": "chat", "content_delta": "x" * 5000, "content_tokens": 900})
        snap = board.snapshot("s")["agents"]["main"]
        self.assertEqual((snap["phase"], len(snap["content_tail"]), len(snap["content_text"])), ("writing", 1600, 5000))
        board.end("s", "main")
        self.assertFalse(board.snapshot("s")["agents"]["main"]["active"])
        board.progress("s", "ghost", {"reasoning_delta": "x"})  # unknown agent: ignored
        self.assertNotIn("ghost", board.snapshot("s")["agents"])


class WorkbenchSetupTests(unittest.TestCase):
    def test_workbench_caps_ultra_compaction_for_coordinator_and_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            with mock.patch.multiple(workbench_cli, ModelRuntime=mock.DEFAULT, Workbench=mock.DEFAULT) as startup, \
                    mock.patch.object(workbench_cli, "SessionStore", return_value=store), \
                    mock.patch.object(workbench_cli, "_serve", return_value=0) as serve:
                for arguments, expected in (([], (115000, 55000, 35000)),
                                            (["--compact-at", "2000"], (2000, 2000, 2000))):
                    with self.subTest(arguments=arguments), mock.patch.object(sys, "argv", ["workbench.py", *arguments]):
                        self.assertEqual(workbench_cli.main(), 0)
                        core = serve.call_args.args[1]
                        self.assertEqual((core.solo_config.compact_at_tokens, core.ultra_settings.compact_at_tokens,
                                          core.ultra_settings.sub_compact_at_tokens), expected)
                startup["ModelRuntime"].return_value.start.assert_not_called()

    def test_repeated_member_events_waiting_and_live_resolve_to_the_same_card(self):
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const node = () => ({
  children: [], append(...children) { this.children.push(...children); },
  querySelector() { return null; }, setAttribute() {}, addEventListener() {},
  classList: { contains() { return false; }, toggle() {}, add() {}, remove() {} },
  insertBefore(child) { this.append(child); }
});
const live = node();
const document = { addEventListener() {}, getElementById: () => live, createElement: node, createElementNS: node };
const context = vm.createContext({ document, location: { hash: "" }, URLSearchParams, assert });
const app = fs.readFileSync("web/app.js", "utf8");
vm.runInContext(app.slice(0, app.indexOf('$("new-session").addEventListener')), context);
vm.runInContext(`
  renderTeamTab = () => {};
  view = freshView("test");
  view.followTail = false;
  const active = { agents: { sub_ui_2: { active: true, phase: "thinking", reasoning_tokens: 12 } } };
  renderLive(active);
  assert.equal(view.members.has("ui_2"), false, "live polling can lead the event replay");
  render({ type: "dispatch_accepted", members: [], subtitle: "Independent attempts" });
  assert.equal(view.currentWave.node.children[0].children[2].textContent, "Independent attempts");
  render({ type: "wave_started", members: ["ui"], agent_ids: { ui: "sub_ui_2" } });
  render({ type: "member_started", member: "ui", agent_id: "sub_ui_2" });
  render({ type: "scheduler", event: "waiting", for_agent: "sub_ui_2", reason: "slot" });
  assert(view.members.get("ui").waiting);
  renderLive(active);
  assert.equal(view.liveRows.get("sub_ui_2").member, "ui");
  assert.equal(view.members.get("ui").liveTokens, 12);
  render({ type: "scheduler", event: "slot_granted", for_agent: "sub_ui_2" });
  assert.equal(view.members.get("ui").waiting, null);
  render({ type: "tool_started", agent: "sub_ui_2", tool: "read_file", arguments: { path: "index.html" } });
  render({ type: "model_turn", agent: "sub_ui_2", reasoning: "The second attempt" });
  assert.equal(view.memberEvents.get("ui").length, 2);
  render({ type: "member_report", member: "ui", agent_id: "sub_ui_2", report: { status: "done" } });
  assert.equal(view.members.get("ui").status, "passed");
  assert.equal(view.members.has("ui_2"), false);
  render({ type: "model_turn", agent: "sub_old" });
  assert.equal(view.memberEvents.get("old").length, 1);
  assert.equal(toolTarget("load_playbook", { name: "maker_checker" }), "Maker + checker");
  assert.match(friendlyError("message longer than 350000 characters"), /too long for a single turn/);
  assert.match(friendlyError("exceeds the entire scheduler context budget"), /too long to fit/);
`, context);
"""
        node = find_node_executable()
        if node is None:
            self.skipTest("Node is not installed in a supported system location")
        result = subprocess.run([node, "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


class EditMessageTests(unittest.TestCase):
    def test_fast_flags_round_trip_and_leave_effort_caps_and_system_prompt_intact(self):
        b = Bench(self)
        b.fake.respond = lambda _body: {"content": "Done"}
        client = b.core.llm
        for mode in ("quick", "solo", "ultra"):
            with self.subTest(mode=mode), mock.patch.object(client, "generate_trajectory",
                                                            wraps=client.generate_trajectory) as generate:
                sid = b.call("/api/sessions", {"mode": mode})[1]["id"]
                route = f"/api/sessions/{sid}"
                self.assertFalse(b.call(route)[1]["live"])
                base = {"text": "Ordinary task", "effort": "high", "web_search": mode == "quick"}
                self.assertEqual(b.call(route + "/message", {**base, "fast": "false"})[0].status, 400)
                for fast in (False, True):
                    self.assertEqual(b.call(route + "/message", {**base, "fast": fast})[0].status, 202)
                    self.assertEqual(b.wait_done(sid)["status"], "done")
                user_events = [e for e in b.call(route + "/events")[1] if e["type"] == "user_message"]
                self.assertEqual([e["fast"] for e in user_events], [False, True])
                request_options = [c.kwargs for c in generate.call_args_list]
                self.assertEqual(len(request_options), 2)
                for field in ("reasoning_effort", "reasoning_cap", "max_tokens", "answer_budget_on_force"):
                    self.assertEqual(request_options[0].get(field), request_options[1].get(field), field)
                messages = generate.call_args_list[1].args[0]
                self.assertEqual(messages[0], generate.call_args_list[0].args[0][0])
                latest_user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
                self.assertNotIn("Fast mode:", latest_user)
                if mode != "quick":
                    self.assertIn("Favor the deliverable" if mode == "solo" else "favoring the deliverable",
                                  messages[0]["content"])
                for fast in (False, True):
                    current = [e for e in b.call(route + "/events")[1] if e["type"] == "user_message"][-1]
                    edit = {**base, "seq": current["seq"], "text": "Edited task", "fast": fast}
                    self.assertEqual(b.call(route + "/edit", edit)[0].status, 202)
                    b.wait_done(sid)
                    edited = [e for e in b.call(route + "/events")[1] if e["type"] == "user_message"][-1]
                    self.assertIs(edited["fast"], fast)
                    self.assertEqual(edited["text"], "Edited task")

    def test_edit_live_status_and_workspace_notice(self):
        b = Bench(self)
        started = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def respond(body):
            last_user = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
            if "Edited" in last_user:
                started.set()
                release.wait(3)
            return {"content": "Done"}

        b.fake.respond = respond
        sid = b.call("/api/sessions", {"mode": "solo"})[1]["id"]
        route = f"/api/sessions/{sid}"
        b.call(route + "/message", {"text": "Initial"})
        b.wait_done(sid)
        workspace = b.store.open(sid).workspace
        workspace.write_text("kept.py", "print(1)")
        seq = next(e["seq"] for e in b.call(route + "/events")[1] if e["type"] == "user_message")
        self.assertEqual(b.call(route + "/edit", {"seq": seq, "text": "Edited"})[0].status, 202)
        try:
            self.assertTrue(started.wait(2))
            self.assertIs(b.call(route)[1]["live"], True)
            events = b.call(route + "/events")[1]
            notice = next(e for e in events if e["type"] == "history_edited")
            self.assertTrue(notice["files_retained"])
            self.assertEqual(notice["edited_seq"], seq)
            self.assertEqual(workspace.read_text("kept.py"), "print(1)")
        finally:
            release.set()
        b.wait_done(sid)
        self.assertIs(b.call(route)[1]["live"], False)

    def test_edit_message_rewinds_history_and_reruns(self):
        b = Bench(self)
        _, meta = b.call("/api/sessions", {"mode": "quick"})
        sid = meta["id"]

        res, _ = b.call(f"/api/sessions/{sid}/message", {"text": "First question"})
        self.assertEqual(res.status, 202)
        b.wait_done(sid)

        res, _ = b.call(f"/api/sessions/{sid}/message", {"text": "Second question"})
        self.assertEqual(res.status, 202)
        b.wait_done(sid)

        events_before = b.call(f"/api/sessions/{sid}/events")[1]
        user_msgs = [e for e in events_before if e["type"] == "user_message"]
        self.assertEqual([e["text"] for e in user_msgs], ["First question", "Second question"])

        # Edit the second message: first stays intact, second and its reply are replaced.
        second_seq = user_msgs[1]["seq"]
        res, _ = b.call(f"/api/sessions/{sid}/edit", {"seq": second_seq, "text": "Edited second question"})
        self.assertEqual(res.status, 202)
        b.wait_done(sid)

        events_after = b.call(f"/api/sessions/{sid}/events")[1]
        user_msgs_after = [e for e in events_after if e["type"] == "user_message"]
        self.assertEqual([e["text"] for e in user_msgs_after], ["First question", "Edited second question"])
        self.assertEqual(len([e for e in events_after if e["type"] == "answer"]), 2)

        # Invalid seq (not a user_message) is refused cleanly.
        res, _ = b.call(f"/api/sessions/{sid}/edit", {"seq": 9999, "text": "Nope"})
        self.assertEqual(res.status, 400)


if __name__ == "__main__":
    unittest.main()
