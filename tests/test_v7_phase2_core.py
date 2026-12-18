"""Phase 2-2: the core entry point (sessions, send, stop, pause/resume, recovery, concurrency)."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness.agent_loop import AgentConfig  # noqa: E402
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.sessions import SessionError, SessionStore  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402
from tests.test_v7_phase1_agent import GOOD_TEST, build_steps, call, scripted  # noqa: E402


def chats(fake):
    return [r["body"] for r in fake.requests if r["path"].startswith("/v1/chat")]


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self.tmp.name) / "ws")

    def tearDown(self):
        self.tmp.cleanup()

    def core(self, fake, **kw):
        core = HarnessCore(DeepConfClient(fake.base_url, {}), self.store, **kw)
        self.addCleanup(core.shutdown)
        return core

    def test_solo_session_runs_and_continues_the_conversation(self):
        steps = build_steps(GOOD_TEST, "Built and tested.") + [
            {"calls": [call("update_todo", items=[{"text": "write calc", "status": "done"}])]},
            {"content": "It adds two numbers."},
        ]
        with FakeLlamaServer(respond=scripted(steps)) as fake:
            core = self.core(fake)
            sid = core.create_session("", "solo")["id"]
            self.assertEqual(core.send_message(sid, "Write calc.py with add() and test it.")["mode"], "solo")
            info = core.wait(sid, 30)
            self.assertEqual(info["status"], "done")
            self.assertEqual(info["title"], "Write calc.py with add() and test it.")
            self.assertEqual(info["todo"][0]["text"], "write calc")
            self.assertEqual(info["todo"][0]["status"], "done")
            self.assertTrue(any(e["tool"] == "run_tests" and e["ok"] for e in info["evidence"]))
            self.assertGreater(info["context"]["prompt_tokens"], 0)
            n = len(chats(fake))
            core.send_message(sid, "What does it do?")
            self.assertEqual(core.wait(sid, 30)["status"], "done")
            follow_up = chats(fake)[n]["messages"]
            self.assertEqual(follow_up[-1], {"role": "user", "content": "What does it do?"})
            self.assertEqual(follow_up[1]["content"], "Write calc.py with add() and test it.")
            answers = [e for e in core.events(sid) if e["type"] == "answer"]
            self.assertEqual([a["text"] for a in answers], ["Built and tested.", "It adds two numbers."])
            self.assertIn("run_tests test_calc.py: ok", answers[0]["ledger"])

    def test_quick_mode_is_one_call_without_tools_and_keeps_history(self):
        with FakeLlamaServer() as fake:
            core = self.core(fake)
            sid = core.create_session("chat", "quick")["id"]
            core.send_message(sid, "hello")
            core.wait(sid, 30)
            core.send_message(sid, "again")
            self.assertEqual(core.wait(sid, 30)["status"], "done")
            bodies = chats(fake)
            self.assertEqual(len(bodies), 2)
            self.assertNotIn("tools", bodies[0])
            self.assertEqual(bodies[0]["chat_template_kwargs"], {"reasoning_effort": "high"})
            self.assertEqual([m["role"] for m in bodies[1]["messages"]], ["system", "user", "assistant", "user"])

    def test_stop_ends_a_running_task_promptly(self):
        loop = [{"calls": [call("list_files")], "delay": 0.2}]

        def respond(body):
            return dict(scripted(loop)(body), delay=0.2)
        with FakeLlamaServer(respond=respond) as fake:
            core = self.core(fake)
            sid = core.create_session("loop", "solo")["id"]
            core.send_message(sid, "go")
            time.sleep(0.7)
            with self.assertRaisesRegex(SessionError, "still working"):
                core.send_message(sid, "second")
            t0 = time.monotonic()
            core.stop(sid)
            info = core.wait(sid, 10)
            self.assertLess(time.monotonic() - t0, 6)
            self.assertEqual(info["status"], "stopped")
            self.assertFalse(info["live"])
            with self.assertRaisesRegex(SessionError, "not working"):
                core.stop(sid)

    def test_pause_holds_between_turns_and_resume_finishes(self):
        steps = [dict(s, delay=0.15) for s in build_steps(GOOD_TEST, "done")]

        def respond(body):
            reply = scripted(steps)(body)
            reply["delay"] = 0.15
            return reply
        with FakeLlamaServer(respond=respond) as fake:
            core = self.core(fake)
            sid = core.create_session("p", "solo")["id"]
            core.send_message(sid, "go")
            time.sleep(0.25)
            core.pause(sid)
            self.assertEqual(core.get_session(sid)["status"], "paused")
            time.sleep(0.6)
            frozen = len(chats(fake))
            time.sleep(0.6)
            self.assertEqual(len(chats(fake)), frozen, "no new model turns while paused")
            core.resume(sid)
            self.assertEqual(core.wait(sid, 30)["status"], "done")
            kinds = [e["type"] for e in core.events(sid)]
            self.assertIn("paused", kinds)
            self.assertIn("resumed", kinds)

    def test_two_sessions_run_at_the_same_time(self):
        steps = build_steps(GOOD_TEST, "done")
        with FakeLlamaServer(respond=scripted(steps)) as fake:
            core = self.core(fake)
            ids = [core.create_session(f"s{i}", "solo")["id"] for i in range(2)]
            for sid in ids:
                core.send_message(sid, "Write calc.py and test it.")
            for sid in ids:
                self.assertEqual(core.wait(sid, 30)["status"], "done")
                self.assertTrue((self.store.base / sid / "files" / "calc.py").is_file())
            listed = core.list_sessions()
            self.assertEqual({r["id"] for r in listed}, set(ids))

    def test_interrupted_sessions_are_marked_stopped_on_startup(self):
        session = self.store.create("crashed", "solo")
        session.update_meta(status="running")
        session.close()
        with FakeLlamaServer() as fake:
            core = self.core(fake)
            info = core.get_session(session.id)
            self.assertEqual(info["status"], "stopped")
            self.assertIn("interrupted", [e["type"] for e in core.events(session.id)])

    def test_delete_restore_and_unavailable_mode(self):
        with FakeLlamaServer() as fake:
            core = self.core(fake)
            sid = core.create_session("u", "ultra")["id"]
            core.runners.pop("ultra")
            with self.assertRaisesRegex(SessionError, "not available yet"):
                core.send_message(sid, "x")
            with self.assertRaises(SessionError):
                core.send_message(sid, "   ")
            entry = core.delete_session(sid)
            self.assertEqual(core.list_sessions(), [])
            self.assertEqual(core.restore_session(entry), sid)
            self.assertEqual(core.get_session(sid)["title"], "u")

    def test_errors_never_leave_a_session_running(self):
        class Broken:
            def generate_trajectory(self, *a, **k):
                raise RuntimeError("boom")
        core = HarnessCore(Broken(), self.store)
        self.addCleanup(core.shutdown)
        sid = core.create_session("b", "quick")["id"]
        core.send_message(sid, "hi")
        info = core.wait(sid, 10)
        self.assertEqual(info["status"], "failed")
        finished = [e for e in core.events(sid) if e["type"] == "run_finished"][-1]
        self.assertIn("boom", finished["error"])


if __name__ == "__main__":
    unittest.main()
