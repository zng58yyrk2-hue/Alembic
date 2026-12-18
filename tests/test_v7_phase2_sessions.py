"""Phase 2-1: the session store (name card + complete event log + task folder per session)."""
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness.agent_loop import AgentConfig, run_agent  # noqa: E402
from src.harness.sessions import EventCursor, SessionError, SessionStore, read_events  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402
from tests.test_v7_phase1_agent import GOOD_TEST, build_steps, call, scripted  # noqa: E402


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self.tmp.name) / "ws")

    def tearDown(self):
        self.tmp.cleanup()

    def test_create_list_and_name_card(self):
        a = self.store.create("  Build   a   game  ", "ultra")
        b = self.store.create("", "quick")
        self.assertEqual(a.meta["title"], "Build a game")
        self.assertEqual(b.meta["title"], "New session")
        self.assertEqual((a.meta["mode"], a.meta["status"]), ("ultra", "idle"))
        self.assertTrue((a.folder / "files").is_dir())
        a.update_meta(status="running", title="Snake")
        self.assertEqual([m["id"] for m in self.store.list()][0], a.id, "most recently updated first")
        self.assertEqual(a.events()[-1]["type"], "session_updated")
        for bad in ({"status": "sleeping"}, {"mode": "turbo"}, {"title": 5}):
            with self.assertRaises(SessionError):
                a.update_meta(**bad)
        for bad_id in ("../x", "a/b", "", "x" * 65):
            with self.assertRaises(SessionError):
                self.store.open(bad_id)
        with self.assertRaises(SessionError):
            self.store.create("x", "turbo")
        a.close()
        b.close()

    def test_concurrent_sessions_never_mix_and_numbers_have_no_gaps(self):
        sessions = [self.store.create(f"s{i}") for i in range(2)]

        def writer(session, tag):
            sink = session.sink(tag)
            for n in range(300):
                sink.emit("tick", n=n, payload="x" * 50)

        threads = [threading.Thread(target=writer, args=(s, f"w{j}")) for s in sessions for j in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for s in sessions:
            events = read_events(s.events_path)
            self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))
            self.assertEqual(sum(e["type"] == "tick" for e in events), 600)
            self.assertEqual({e["session"] for e in events}, {s.id})
            s.close()

    def test_one_writer_per_session_across_processes(self):
        s = self.store.create("x")
        with self.assertRaisesRegex(SessionError, "already open for writing"):
            self.store.open(s.id, writable=True)
        code = ("import sys; sys.path.insert(0, %r)\n"
                "from pathlib import Path\nfrom src.harness.sessions import SessionStore, SessionError\n"
                "st = SessionStore(Path(%r))\n"
                "try:\n    st.open(%r, writable=True); print('OPENED')\n"
                "except SessionError:\n    print('REFUSED')\n"
                "print(len(st.open(%r).events()))\n") % (str(ROOT), str(self.store.base), s.id, s.id)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30).stdout.split()
        self.assertEqual(out, ["REFUSED", "1"], "other processes may read but not write")
        reader = self.store.open(s.id)
        with self.assertRaises(SessionError):
            reader.append("x", agent="host")
        s.close()
        self.store.open(s.id, writable=True).close()

    def test_partial_last_line_from_a_crash_is_ignored_then_repaired(self):
        s = self.store.create("x")
        s.sink("main").emit("a")
        s.close()
        with open(s.events_path, "ab") as fh:
            fh.write(b'{"seq": 3, "type": "half-writ')
        self.assertEqual([e["type"] for e in read_events(s.events_path)], ["session_created", "a"])
        again = self.store.open(s.id, writable=True)
        again.sink("main").emit("b")
        self.assertEqual([(e["seq"], e["type"]) for e in again.events()], [(1, "session_created"), (2, "a"), (3, "b")])
        again.close()

    def test_event_cursor_only_parses_new_complete_lines_and_detects_truncation(self):
        s = self.store.create("cursor")
        self.addCleanup(s.close)
        for n in range(100):
            s.append("tick", agent="host", n=n)
        cursor = EventCursor(s.events_path, since=s.seq - 1)
        self.assertEqual([e["n"] for e in cursor.read()], [99])
        offset = cursor.offset
        with mock.patch("src.harness.sessions.json.loads", wraps=json.loads) as loads:
            self.assertEqual(cursor.read(), [])
            self.assertEqual(loads.call_count, 0)
            with s.events_path.open("ab") as log:
                log.write(b'{"seq":102,"type":"answer"')
            self.assertEqual(cursor.read(), [])
            self.assertEqual(cursor.offset, offset)
            self.assertEqual(loads.call_count, 0)
            with s.events_path.open("ab") as log:
                log.write(b'}\n')
            self.assertEqual(cursor.read(), [{"seq": 102, "type": "answer"}])
            self.assertEqual(loads.call_count, 1)
            self.assertEqual(cursor.read(), [])
            self.assertEqual(loads.call_count, 1)
        with s.events_path.open("wb") as log:
            log.write(b'{"seq":1,"type":"reset"}\n')
        self.assertIsNone(cursor.read())

    def test_trash_and_restore(self):
        s = self.store.create("keep me")
        sid = s.id
        with self.assertRaisesRegex(SessionError, "stop the session"):
            self.store.delete(sid)
        s.update_meta(status="running")
        s.close()
        with self.assertRaisesRegex(SessionError, "stop the session"):
            self.store.delete(sid)
        w = self.store.open(sid, writable=True)
        w.update_meta(status="stopped")
        w.close()
        entry = self.store.delete(sid)
        self.assertEqual(self.store.list(), [])
        self.assertEqual(self.store.trashed(), [entry])
        self.assertEqual(self.store.restore(entry), sid)
        self.assertEqual(self.store.list()[0]["title"], "keep me")
        with self.assertRaises(SessionError):
            self.store.restore("../../etc--1")

    def test_live_subscription(self):
        s = self.store.create("x")
        seen = []
        unsubscribe = s.subscribe(seen.append)
        s.sink("main").emit("hello")
        unsubscribe()
        s.sink("main").emit("after")
        self.assertEqual([e["type"] for e in seen], ["hello"])
        self.assertEqual([e["seq"] for e in s.events(since=2)], [3])
        s.close()


class AgentInSessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self.tmp.name) / "ws")

    def tearDown(self):
        self.tmp.cleanup()

    def test_log_rebuilds_the_exact_conversation(self):
        answer = "Built calc.py; tests pass."
        checklist = [{"text": "write calc", "status": "done"}, {"text": "test it", "status": "done"}]
        steps = build_steps(GOOD_TEST, answer) + [{"calls": [call("update_todo", items=checklist)]}]
        with self.store.create("calc", "solo") as s, FakeLlamaServer(respond=scripted(steps)) as fake:
            result = run_agent(DeepConfClient(fake.base_url, {}), "Write calc.py and test it.", AgentConfig(),
                               workspace=s.workspace, log=s.sink("solo"))
            requests = [r["body"]["messages"] for r in fake.requests if r["path"].startswith("/v1/chat")]
            rebuilt = s.rebuild_messages("solo")
            self.assertEqual(result.status, "done")
            self.assertEqual(result.answer, answer)
            self.assertEqual(result.todo, checklist)
            self.assertEqual(len(requests), 6)
            for sent in requests:
                self.assertEqual(rebuilt[:len(sent)], sent, "everything the model saw, byte for byte")
            self.assertEqual(requests[-1][-2]["content"], answer)
            self.assertIn("bring your checklist in line", requests[-1][-1]["content"])
            self.assertEqual(rebuilt[:-2], requests[-1])
            final_call, = rebuilt[-2]["tool_calls"]
            self.assertEqual(final_call["function"], {"name": "update_todo", "arguments": json.dumps({"items": checklist})})
            self.assertEqual(rebuilt[-1], {"role": "tool", "tool_call_id": final_call["id"], "content": "checklist updated"})
            usage = s.context_usage()
            self.assertEqual(len(usage), len(requests))
            self.assertTrue(all(u["agent"] == "solo" and u["prompt_tokens"] > 0 for u in usage))
            self.assertTrue((s.folder / "files" / "calc.py").is_file())

    def test_stopped_task_continues_from_the_log_step_by_step(self):
        steps = build_steps(GOOD_TEST, "Done.")
        with FakeLlamaServer(respond=scripted(steps)) as fake:
            client = DeepConfClient(fake.base_url, {})
            with self.store.create("calc", "solo") as s:
                first = run_agent(client, "Write calc.py and test it.", AgentConfig(max_turns=2),
                                  workspace=s.workspace, log=s.sink("solo"))
                self.assertEqual(first.status, "max_turns")
                sid = s.id
            # a new process would do exactly this: reopen, rebuild, continue
            with self.store.open(sid, writable=True) as s:
                history = s.rebuild_messages("solo")
                n_before = len(fake.requests)
                second = run_agent(client, "", AgentConfig(), workspace=s.workspace, log=s.sink("solo"),
                                   history=history)
                self.assertEqual(second.status, "done", second.error)
                first_continued = fake.requests[n_before]["body"]["messages"]
                self.assertEqual(first_continued, history, "the continued request starts from the logged history")
                self.assertTrue((s.folder / "files" / "test_calc.py").is_file())
                self.assertIn("run_tests test_calc.py: ok", second.ledger())
                with self.assertRaises(ValueError):
                    run_agent(client, "", AgentConfig(system="other"), workspace=s.workspace,
                              log=s.sink("solo"), history=history)


if __name__ == "__main__":
    unittest.main()
