"""Phase 2-5: sub-agent waves, hand-in reports checked by the host, send-back and its limits."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness import dispatch as D  # noqa: E402
from src.harness import tools as T  # noqa: E402
from src.harness.agent_loop import RunControl  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.harness.team import MAX_REWORK, Team, format_summary, host_checks  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402


def call(name, **args):
    return (name, json.dumps(args))


def module(name, ok=True):
    impl = f"def {name}(x):\n    return x * 2\n"
    test = (f"import unittest\nfrom {name} import {name}\n\nclass T(unittest.TestCase):\n"
            f"    def test_it(self):\n        self.assertEqual({name}(3), {6 if ok else 7})\n")
    return impl, test


def honest(name):
    impl, test = module(name)
    return [{"content": f"```python\n{impl}```", "calls": [call("write_file", path=f"{name}.py", block=1)]},
            {"content": f"```python\n{test}```", "calls": [call("write_file", path=f"test_{name}.py", block=1)]},
            {"calls": [call("run_tests", path=f"test_{name}.py")]},
            {"calls": [call("submit_report", status="done", summary=f"{name} built, 1 test passes")]}]


SECRET_THINKING = "PRIVATE-SCRATCH-THOUGHTS"


def team_respond(scripts):
    """Each sub-agent follows its own script; a script may differ after coordinator feedback."""
    def respond(body):
        msgs = body["messages"]
        name = re.search(r"YOUR JOB \((\w+)\)", msgs[1]["content"]).group(1)
        reworks = sum(1 for m in msgs if m["role"] == "user" and "COORDINATOR FEEDBACK" in str(m["content"]))
        steps = scripts[name][min(reworks, len(scripts[name]) - 1)]
        since = [i for i, m in enumerate(msgs) if m["role"] == "user"][-1]
        i = sum(1 for m in msgs[since:] if m["role"] == "assistant")
        step = steps[min(i, len(steps) - 1)]
        return {"reasoning": SECRET_THINKING, "content": step.get("content", ""), "tool_calls": step.get("calls", [])}
    return respond


class TeamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self.tmp.name) / "ws")
        self.session = self.store.create("team", "ultra")
        self.session.workspace.write_text("BRIEF.md", "Each module exposes one function NAME(x) returning 2x.\n")

    def tearDown(self):
        self.session.close()
        self.tmp.cleanup()

    def order(self, names):
        tasks = [dict(name=n, goal=f"write {n}.py with {n}(x) = 2x and a unit test", effort="high",
                      owns=[f"{n}.py", f"test_{n}.py"], acceptance=[{"tool": "run_tests", "path": f"test_{n}.py"}])
                 for n in names]
        order, errors = D.review({"brief_file": "BRIEF.md", "tasks": tasks}, self.session.workspace,
                                 caller_role="main", waves_used=0)
        self.assertEqual(errors, [])
        return order

    def team(self, fake):
        client = DeepConfClient(fake.base_url, {})
        return Team(self.session, lambda agent: client, RunControl())

    def test_worker_defaults_and_agent_ids_stay_unique_across_waves(self):
        steps = {"ui": [[{"calls": [call("submit_report", status="done", summary="UI ready")]}]]}
        with FakeLlamaServer(respond=team_respond(steps)) as fake:
            team = self.team(fake)
            order = self.order(["ui"])
            team.spawn(order)
            self.assertEqual(team._config(team.members["ui"], {}).compact_at_tokens, 35000)
            team.spawn(order)
            self.team(fake).spawn(order)  # A later request constructs a new Team for the same session.
        events = self.session.events()
        expected = ["sub_ui", "sub_ui_2", "sub_ui_3"]
        self.assertEqual([e["agent_ids"]["ui"] for e in events if e["type"] == "wave_started"], expected)
        for kind in ("member_started", "member_report"):
            self.assertEqual([(e["member"], e["agent_id"]) for e in events if e["type"] == kind],
                             [("ui", agent) for agent in expected])

    def test_wave_reports_are_host_checked_and_lazy_work_is_sent_back(self):
        lazy_first = [{"calls": [call("submit_report", status="done", summary="All done, tests pass!")]}]
        scripts = {"alpha": [honest("alpha")], "beta": [lazy_first, honest("beta")]}
        with FakeLlamaServer(respond=team_respond(scripts)) as fake:
            team = self.team(fake)
            summary = team.spawn(self.order(["alpha", "beta"]))
            alpha, beta = summary["reports"]
            self.assertTrue(alpha["host_checks"][0]["ok"])
            self.assertEqual(beta["status"], "done", "beta CLAIMS it is done ...")
            self.assertFalse(beta["host_checks"][0]["ok"], "... but the host's own check fails")
            self.assertFalse(summary["all_passed"])
            text = format_summary(summary)
            self.assertIn("beta - reported done", text)
            self.assertIn("run_tests test_beta.py: FAIL", text)
            self.assertNotIn(SECRET_THINKING, text, "sub-agent thinking never reaches the coordinator")
            again = team.send_back([{"name": "beta", "feedback": "test_beta.py does not exist; write and run it"}])
            self.assertTrue(again["ok"])
            self.assertTrue(again["reports"][0]["host_checks"][0]["ok"])
            self.assertTrue(again["all_passed"])
            self.assertEqual(again["reports"][0]["reworks"], 1)
            feedback = [r["body"]["messages"] for r in fake.requests if "COORDINATOR FEEDBACK" in json.dumps(r["body"])]
            self.assertTrue(feedback[0][1]["content"].startswith("You are one member"), "continues the same conversation")

    def test_no_progress_and_rework_limit(self):
        stubborn = [{"calls": [call("submit_report", status="done", summary="fixed")]}]
        scripts = {"gamma": [stubborn]}
        with FakeLlamaServer(respond=team_respond(scripts)) as fake:
            team = self.team(fake)
            team.spawn(self.order(["gamma"]))
            first = team.send_back([{"name": "gamma", "feedback": "the test file is missing"}])
            self.assertTrue(first["reports"][0]["no_progress"], "same failure after a rework")
            refused = team.send_back([{"name": "gamma", "feedback": "try again"}])
            self.assertFalse(refused["ok"])
            self.assertIn("no progress", refused["errors"][0])
            self.assertIn("no team member", team.send_back([{"name": "nobody", "feedback": "x"}])["errors"][0])
            self.assertIn("feedback is empty", team.send_back([{"name": "gamma", "feedback": " "}])["errors"][0])

    def test_rework_cap(self):
        impl, bad_test = module("delta", ok=False)
        failing = [{"content": f"```python\n{impl}```", "calls": [call("write_file", path="delta.py", block=1)]},
                   {"content": f"```python\n{bad_test}```", "calls": [call("write_file", path="test_delta.py", block=1)]},
                   {"calls": [call("submit_report", status="partial", summary="test fails")]}]
        two_failures = bad_test + "\n    def test_more(self):\n        self.assertEqual(delta(1), 3)\n"
        alternate = [{"content": f"```python\n{two_failures}```",  # fails differently: not "no progress"
                      "calls": [call("write_file", path="test_delta.py", block=1)]},
                     {"calls": [call("submit_report", status="blocked", summary="cannot")]}]
        scripts = {"delta": [failing, alternate, failing]}
        with FakeLlamaServer(respond=team_respond(scripts)) as fake:
            team = self.team(fake)
            team.spawn(self.order(["delta"]))
            for _ in range(MAX_REWORK):
                self.assertTrue(team.send_back([{"name": "delta", "feedback": "make the test pass"}])["ok"])
            capped = team.send_back([{"name": "delta", "feedback": "again"}])
            self.assertIn(f"already sent back {MAX_REWORK} times", capped["errors"][0])

    def test_members_assemble_owned_files_and_receive_identical_shared_prefixes(self):
        workspace = self.session.workspace
        workspace.write_text("z.py", "z = 3\n")
        workspace.write_text("a.py", "a = 1\n")
        order = self.order(["alpha", "beta"])
        order.tasks[0].reads = ["z.py", "a.py", "alpha-reference.md"]
        order.tasks[1].reads = ["a.py", "z.py"]
        scripts = {
            "alpha": [[{"calls": [
                call("assemble_files", path="alpha.py", parts=["z.py", "a.py"]),
                call("assemble_files", path="beta.py", parts=["a.py"]),
            ]}, {"calls": [call("submit_report", status="done", summary="assembled")]}]],
            "beta": [[{"calls": [call("submit_report", status="done", summary="done")]}]],
        }
        with FakeLlamaServer(respond=team_respond(scripts)) as fake:
            self.team(fake).spawn(order)
            prompts = {r["body"]["messages"][1]["content"] for r in fake.requests}
        self.assertEqual(len(prompts), 2)
        prefixes = [prompt.split("YOUR JOB (", 1)[0] for prompt in prompts]
        self.assertEqual(prefixes[0], prefixes[1])
        self.assertLess(prefixes[0].index("a = 1"), prefixes[0].index("z = 3"))
        self.assertNotIn("alpha-reference.md", prefixes[0])
        self.assertTrue(any("Useful files to read first: alpha-reference.md" in prompt for prompt in prompts))
        self.assertEqual(workspace.read_text("alpha.py"), "z = 3\na = 1\n")
        self.assertFalse((workspace.root / "beta.py").exists())
        error = next(e for e in self.session.events() if e["type"] == "tool_finished" and not e["ok"])
        self.assertIn("you may only write inside", error["output"])

    def test_stop_skips_member_and_wave_checks(self):
        control = RunControl()
        control.stop()
        team = Team(self.session, lambda _: None, control)
        with mock.patch("src.harness.team.host_checks") as check:
            summary = team.spawn(self.order(["alpha", "beta"]))
            check.assert_not_called()
        self.assertTrue(summary["cancelled"])
        self.assertEqual(summary["team_checks"], [])
        self.assertTrue(all(r["agent_status"] == "cancelled" and r["host_checks"] == [] for r in summary["reports"]))
        self.assertIn("skipped after Stop", format_summary(summary))
        self.assertNotIn("FAIL", format_summary(summary))

    def test_stop_during_a_check_discards_its_incomplete_verdict_and_skips_the_rest(self):
        control = RunControl()

        def interrupted(*_):
            control.stop()
            return T.ToolResult("[FAILED] process terminated", ok=False)

        checks = [{"tool": "run_tests", "path": "first.py"}, {"tool": "run_python", "path": "second.py"}]
        with mock.patch.object(T, "execute", side_effect=interrupted) as check:
            self.assertEqual(host_checks(self.session, checks, control.cancel), [])
            self.assertEqual(check.call_count, 1)

    def test_members_cannot_write_each_others_files(self):
        nosy = [{"calls": [call("write_file", path="alpha.py", content="hacked = True\n")]},
                {"calls": [call("submit_report", status="blocked", summary="could not write alpha.py")]}]
        scripts = {"alpha": [honest("alpha")], "nosy": [nosy]}
        with FakeLlamaServer(respond=team_respond(scripts)) as fake:
            team = self.team(fake)
            team.spawn(self.order(["alpha", "nosy"]))
            self.assertNotIn("hacked", self.session.workspace.read_text("alpha.py"))
            refused = [e for e in self.session.events() if e["type"] == "tool_finished" and e["agent"] == "sub_nosy"
                       and not e["ok"]]
            self.assertIn("you may only write inside", refused[0]["output"])

    def test_single_member_wave_reuses_checks_and_parallel_host_checks_preserves_order(self):
        scripts = {"solo": [honest("solo")]}
        real_exec = T.execute
        check_calls = []

        def tracked(name, ctx, args):
            if name == "run_tests" and ctx.write_scope is None:
                check_calls.append(args.get("path"))
            return real_exec(name, ctx, args)

        with FakeLlamaServer(respond=team_respond(scripts)) as fake, \
                mock.patch.object(T, "execute", side_effect=tracked):
            summary = self.team(fake).spawn(self.order(["solo"]))
        self.assertTrue(summary["all_passed"])
        self.assertEqual(check_calls, ["test_solo.py"], "single-member wave should not run the same host check twice")

        # Multi-check parallel mode preserves exact check order.
        self.session.workspace.write_text("p1.py", "print(1)\n")
        self.session.workspace.write_text("p2.py", "print(2)\n")
        checks = [{"tool": "run_python", "path": "p1.py"}, {"tool": "run_python", "path": "p2.py"}]
        res = host_checks(self.session, checks, RunControl().cancel, parallel=True)
        self.assertEqual([c["path"] for c in res], ["p1.py", "p2.py"])
        self.assertTrue(all(c["ok"] for c in res))


if __name__ == "__main__":
    unittest.main()
