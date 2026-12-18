"""Phase 2-6: the Ultra coordinator end to end on a scripted fake model."""
import json
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness.agent_loop import AgentConfig, run_agent  # noqa: E402
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.orchestrator import MAIN_SYSTEM, UltraSettings, user_requested_team  # noqa: E402
from src.harness.scheduler import SlotScheduler  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.harness.web_search import with_web_prompt  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402
from tests.test_v7_phase2_team import SECRET_THINKING, call, honest  # noqa: E402


def job(name):
    return dict(name=name, goal=f"write {name}.py with {name}(x) = 2x and a unit test", effort="high",
                owns=[f"{name}.py", f"test_{name}.py"], acceptance=[{"tool": "run_tests", "path": f"test_{name}.py"}])


LAZY = [{"calls": [call("submit_report", status="done", summary="All done, tests pass!")]}]
BRIEF = "Each module NAME.py exposes NAME(x) returning 2*x, with a unittest file test_NAME.py.\n"

MAIN_TEAM = [
    {"calls": [call("update_todo", items=[{"text": "brief", "status": "in_progress"},
                                          {"text": "team", "status": "pending"}])]},
    {"calls": [("load_playbook", json.dumps({"name": "split_modules"}))]},
    {"content": f"```markdown\n{BRIEF}```", "calls": [call("write_file", path="BRIEF.md", block=1)]},
    {"calls": [call("spawn_subagents", brief_file="BRIEF.md", tasks=[job(f"m{i}") for i in range(5)])]},
    {"calls": [call("spawn_subagents", brief_file="BRIEF.md", tasks=[job("alpha"), job("beta")])]},
    {"calls": [call("send_back", items=[{"name": "beta", "feedback": "test_beta.py is missing; write and run it"}])]},
    {"calls": [call("run_tests", path="test_alpha.py")]},
    {"content": "Built alpha.py and beta.py with tests; all checks pass."},
]


def ultra_respond(main_steps, subs, delay=0.0):
    def respond(body):
        msgs = body["messages"]
        if msgs[0]["content"] == with_web_prompt(MAIN_SYSTEM):
            i = sum(1 for m in msgs if m["role"] == "assistant")
            step = main_steps[min(i, len(main_steps) - 1)]
            return {"reasoning": "coordinating", "content": step.get("content", ""),
                    "tool_calls": step.get("calls", []), "delay": delay}
        name = re.search(r"YOUR JOB \((\w+)\)", msgs[1]["content"]).group(1)
        reworks = sum(1 for m in msgs if m["role"] == "user" and "COORDINATOR FEEDBACK" in str(m["content"]))
        steps = subs[name][min(reworks, len(subs[name]) - 1)]
        since = [k for k, m in enumerate(msgs) if m["role"] == "user"][-1]
        i = sum(1 for m in msgs[since:] if m["role"] == "assistant")
        step = steps[min(i, len(steps) - 1)]
        return {"reasoning": SECRET_THINKING, "content": step.get("content", ""),
                "tool_calls": step.get("calls", []), "delay": delay}
    return respond


class UltraTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self.tmp.name) / "ws")

    def tearDown(self):
        self.tmp.cleanup()

    def core(self, fake, **kw):
        core = HarnessCore(DeepConfClient(fake.base_url, {}), self.store, **kw)
        self.addCleanup(core.shutdown)
        return core

    def test_full_team_run(self):
        subs = {"alpha": [honest("alpha")], "beta": [LAZY, honest("beta")]}
        with FakeLlamaServer(respond=ultra_respond(MAIN_TEAM, subs), n_slots=4) as fake:
            core = self.core(fake, scheduler=SlotScheduler(4, 65536))
            sid = core.create_session("team job", "ultra")["id"]
            core.send_message(sid, "Build alpha and beta modules with tests.")
            info = core.wait(sid, 60)
            events = core.events(sid)
            self.assertEqual(info["status"], "done", [
                {k: e.get(k) for k in ("agent", "type", "status", "error", "errors", "detail")}
                for e in events if e["type"] in ("run_finished", "task_finished", "format_error")])
            refused = [e for e in events if e["type"] == "dispatch_refused"]
            self.assertIn("at most 4 sub-agents", refused[0]["reasons"][0])
            reports = {e["report"]["name"]: e["report"] for e in events if e["type"] == "member_report"}
            self.assertTrue(reports["beta"]["host_checks"][0]["ok"], "beta's latest report: fixed after send-back")
            answer = [e for e in events if e["type"] == "answer"][-1]
            self.assertEqual(answer["team"], ["alpha", "beta"])
            self.assertIn("run_tests test_beta.py: ok", answer["ledger"])
            self.assertIn("[team check]", answer["ledger"])
            main_bodies = [r["body"] for r in fake.requests if r["path"].startswith("/v1/chat")
                           and r["body"]["messages"][0]["content"] == with_web_prompt(MAIN_SYSTEM)]
            sub_bodies = [r["body"] for r in fake.requests if r["path"].startswith("/v1/chat")
                          and r["body"]["messages"][0]["content"] != with_web_prompt(MAIN_SYSTEM)]
            self.assertEqual(main_bodies[0]["max_tokens"], 20480)
            self.assertEqual(sub_bodies[0]["max_tokens"], 15360)
            self.assertNotIn(SECRET_THINKING, json.dumps(main_bodies), "the coordinator never sees member thinking")
            self.assertEqual({b["id_slot"] for b in main_bodies}, {0}, "coordinator keeps its reserved slot")
            self.assertNotIn(0, {b["id_slot"] for b in sub_bodies}, "members never use the coordinator's slot")
            self.assertIn("spawn_subagents", [t["function"]["name"] for t in main_bodies[0]["tools"]])
            self.assertNotIn("spawn_subagents", [t["function"]["name"] for t in sub_bodies[0]["tools"]])
            self.assertEqual(core.scheduler.snapshot()["reserved"], {}, "reservation released at the end")

    def test_team_sources_assemble_into_one_deliverable(self):
        # Workers implement and test separate sources; the coordinator bundles their actual bytes.
        subs = {name: [honest(name)] for name in ("alpha", "beta")}
        main = MAIN_TEAM[:3] + [MAIN_TEAM[4],
            {"calls": [call("assemble_files", path="bundle.py", parts=["alpha.py", "beta.py"])]},
            {"content": "Built the bundle."}]
        with FakeLlamaServer(respond=ultra_respond(main, subs)) as fake:
            core = self.core(fake)
            sid = core.create_session("", "ultra")["id"]
            core.send_message(sid, "Deliver both functions in one source file.")
            self.assertEqual(core.wait(sid, 60)["status"], "done")
            ws = core._session(sid).workspace
            self.assertEqual(ws.read_text("bundle.py"), ws.read_text("alpha.py") + ws.read_text("beta.py"))
            answer = next(e for e in core.events(sid) if e["type"] == "answer")
            self.assertEqual(answer["team"], ["alpha", "beta"])
            self.assertNotIn("FAILED", answer["ledger"])

    def test_simple_question_needs_no_team(self):
        main = [{"content": "Paris."}]
        with FakeLlamaServer(respond=ultra_respond(main, {})) as fake:
            core = self.core(fake)
            sid = core.create_session("", "ultra")["id"]
            core.send_message(sid, "Capital of France?")
            self.assertEqual(core.wait(sid, 30)["status"], "done")
            events = core.events(sid)
            self.assertEqual([e["text"] for e in events if e["type"] == "answer"], ["Paris."])
            self.assertFalse([e for e in events if e["type"] in ("member_started", "dispatch_accepted")])
            self.assertEqual(sum(e["type"] == "model_turn" for e in events), 1)
            self.assertEqual(next(e["team"] for e in events if e["type"] == "answer"), [])

    def test_member_cannot_hire_its_own_team(self):
        nested = [{"calls": [call("spawn_subagents", brief_file="BRIEF.md", tasks=[job("sub2")])]},
                  {"calls": [call("submit_report", status="blocked", summary="no team tool")]}]
        main = MAIN_TEAM[:3] + [{"calls": [call("spawn_subagents", brief_file="BRIEF.md", tasks=[job("alpha")])]},
                                {"content": "alpha could not finish."}]
        with FakeLlamaServer(respond=ultra_respond(main, {"alpha": [nested]})) as fake:
            core = self.core(fake)
            sid = core.create_session("", "ultra")["id"]
            core.send_message(sid, "go")
            core.wait(sid, 60)
            errors = [e for e in core.events(sid) if e["type"] == "format_error" and e["agent"] == "sub_alpha"]
            self.assertIn("unknown tool 'spawn_subagents'", errors[0]["errors"][0])
            self.assertFalse([e for e in core.events(sid) if e["type"] == "member_started" and e["member"] == "sub2"])

    def test_stop_reaches_every_member(self):
        slow = [{"calls": [call("read_file", path="BRIEF.md", start_line=i, max_lines=1)]}
                for i in range(1, 16)]
        main = MAIN_TEAM[:3] + [{"calls": [call("spawn_subagents", brief_file="BRIEF.md",
                                                 tasks=[job("alpha"), job("beta")])]}, {"content": "x"}]
        with FakeLlamaServer(respond=ultra_respond(main, {"alpha": [slow], "beta": [slow]}, delay=0.1)) as fake:
            core = self.core(fake)
            sid = core.create_session("", "ultra")["id"]
            core.send_message(sid, "go")
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and not any(
                    e["type"] == "member_started" for e in core.events(sid)):
                time.sleep(0.1)
            time.sleep(0.5)
            core.stop(sid)
            self.assertEqual(core.wait(sid, 20)["status"], "stopped")
            time.sleep(0.3)
            alive = [t.name for t in threading.enumerate() if t.name.startswith(sid)]
            self.assertEqual(alive, [], "no member thread survives a stop")
            reports = [e["report"] for e in core.events(sid) if e["type"] == "member_report"]
            self.assertEqual({r["agent_status"] for r in reports}, {"cancelled"})

    def test_user_requested_team_detection(self):
        for yes in ("请开团分工完成", "麻烦派几个小弟一起做", "组队做这两个模块", "Please spawn subagents for this",
                    "Use a team of workers to split the work across sub-agents"):
            self.assertTrue(user_requested_team(yes), yes)
        for no in ("", "法国的首都是哪里？", "Build an inventory package with 4 modules",
                   "不要开团，你自己做", "别叫小弟，单干就行", "Do not use subagents", "without a team"):
            self.assertFalse(user_requested_team(no), no)

    def test_explicit_team_request_nudges_lazy_coordinator(self):
        subs = {"alpha": [honest("alpha")], "beta": [honest("beta")]}
        # Turn 1: coordinator tries to answer directly; after nudge it writes BRIEF.md and spawns alpha + beta
        lazy_then_team = [
            {"content": "I did it myself directly."},
            {"content": f"```markdown\n{BRIEF}```", "calls": [call("write_file", path="BRIEF.md", block=1)]},
            {"calls": [call("spawn_subagents", brief_file="BRIEF.md", tasks=[job("alpha"), job("beta")])]},
            {"content": "Team built alpha.py and beta.py."},
        ]
        for label, prompt, flag in (
            ("natural_language", "请开团派小弟分工做 alpha 和 beta。", False),
            ("explicit_flag", "Build alpha and beta.", True),
        ):
            with self.subTest(label=label), FakeLlamaServer(respond=ultra_respond(lazy_then_team, subs)) as fake:
                core = self.core(fake)
                sid = core.create_session("", "ultra")["id"]
                core.send_message(sid, prompt, require_team=flag)
                info = core.wait(sid, 60)
                self.assertEqual(info["status"], "done")
                events = core.events(sid)
                self.assertTrue(any(e["type"] == "team_required_nudge" for e in events))
                answer = [e for e in events if e["type"] == "answer"][-1]
                self.assertEqual(answer["team"], ["alpha", "beta"])

    def test_team_nudge_is_bounded(self):
        stubborn = [{"content": "Still answering solo."}]
        with FakeLlamaServer(respond=ultra_respond(stubborn, {})) as fake:
            core = self.core(fake)
            sid = core.create_session("", "ultra")["id"]
            core.send_message(sid, "请开团做这个任务")
            info = core.wait(sid, 30)
            self.assertEqual(info["status"], "done")
            events = core.events(sid)
            nudges = [e for e in events if e["type"] == "team_required_nudge"]
            self.assertEqual(len(nudges), UltraSettings().max_team_nudges)
            self.assertEqual(sum(e["type"] == "model_turn" for e in events), 1 + UltraSettings().max_team_nudges)


class CompactionTests(unittest.TestCase):
    def test_long_context_is_condensed_and_replays_exactly(self):
        counter = {"n": 0}
        lock = threading.Lock()

        def respond(body):
            with lock:
                counter["n"] += 1
                n = counter["n"]
            if n < 15:
                return {"reasoning": "r", "tool_calls": [call("read_file", path="notes.txt", start_line=n, max_lines=1)]}
            return {"reasoning": "r", "content": "done"}
        with tempfile.TemporaryDirectory() as tmp, FakeLlamaServer(respond=respond) as fake:
            store = SessionStore(Path(tmp) / "ws")
            with store.create("long", "solo") as s:
                s.workspace.write_text("notes.txt", "\n".join(f"Line {n}: " + "details " * 15 for n in range(1, 16)))
                result = run_agent(DeepConfClient(fake.base_url, {}), "Read the notes one line at a time.",
                                   AgentConfig(compact_at_tokens=600, compact_keep_messages=4, max_turns=40),
                                   workspace=s.workspace, log=s.sink("solo"))
                replaced = [e for e in s.events() if e["type"] == "messages_replaced"]
                self.assertTrue(replaced, "compaction happened")
                self.assertLess(replaced[0]["after"], replaced[0]["before"])
                bodies = [r["body"]["messages"] for r in fake.requests if r["path"].startswith("/v1/chat")]
                after = bodies[-1]
                self.assertEqual(after[0]["role"], "system")
                self.assertIn("HOST NOTE", after[2]["content"])
                tool_ids = {m["tool_call_id"] for m in after if m["role"] == "tool"}
                call_ids = {c["id"] for m in after if m["role"] == "assistant" for c in m.get("tool_calls", [])}
                self.assertEqual(tool_ids, call_ids, "no tool result lost its call")
                self.assertEqual(s.rebuild_messages("solo")[:len(after)], after, "replay follows the compaction")
                self.assertIn(result.status, ("done", "max_turns"))


if __name__ == "__main__":
    unittest.main()
