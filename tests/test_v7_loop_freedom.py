"""Agent-loop regressions with a scripted model in memory."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.core.deepconf import TrajectoryResult
from src.harness import tools as T
from src.harness.agent_loop import AgentConfig, RunControl, limit_report, run_agent
from src.harness.core import HarnessCore
from src.harness.orchestrator import UltraSettings, main_config
from src.harness.sessions import SessionStore
from src.harness.team import Team
from src.harness.workspace import Workspace


def tool(name, **args):
    return name, args


def todo(status):
    return tool("update_todo", items=[{"text": "Build the page", "status": status}])


class ScriptedModel:
    def __init__(self, steps):
        self.steps = iter(steps)
        self.prompts = []
        self.options = []

    def generate_trajectory(self, messages, **kwargs):
        self.prompts.append(messages)
        self.options.append(kwargs)
        step = next(self.steps)
        if isinstance(step, tuple):
            content, calls = step
        else:
            content, calls = (step, []) if isinstance(step, str) else ("", step)
        return TrajectoryResult(
            branch_id=kwargs["branch_id"], content=content, reasoning="",
            wall_s=0.0, ttft_s=0.0, prompt_tokens=100, reasoning_tokens=0, content_tokens=4, total_gen_tokens=12,
            finish_reason="tool_calls" if calls else "stop", mean_conf=0.0, min_group_conf_64=0.0,
            tail_conf_10pct=0.0, mean_chosen_lp=0.0,
            tool_calls=[{"id": f"call_{i}", "type": "function",
                         "function": {"name": name, "arguments": json.dumps(args)}}
                        for i, (name, args) in enumerate(calls)],
        )


class LoopFreedomTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.workspace = Workspace(self.root / "files")

    def run_steps(self, steps, **settings):
        model = ScriptedModel(steps)
        result = run_agent(model, "Build a page.", AgentConfig(**settings), workspace=self.workspace)
        return result, model.prompts

    def test_default_turn_backstops(self):
        with SessionStore(self.root / "sessions").create("test", "ultra") as session:
            team = Team(session, lambda _: None, RunControl())
            self.assertEqual((AgentConfig().max_turns, UltraSettings().main_max_turns,
                              UltraSettings().sub_max_turns, team.sub_max_turns), (200, 200, 60, 60))

    def test_stall_warns_on_third_repeat_and_stops_on_fifth(self):
        self.workspace.write_text("index.html", "page")
        repeating = [tool("read_file", **({"path": "index.html", "start_line": 1} if i % 2 == 0
                                         else {"start_line": 1, "path": "index.html"})) for i in range(5)]
        result, prompts = self.run_steps([[item] for item in repeating], limit_handover=True)
        self.assertEqual((result.status, result.turns), ("stalled", 5))
        self.assertIn("任务卡住了", result.answer)
        self.assertIn("index.html", result.answer)
        self.assertNotIn("not making progress", prompts[2][-1]["content"])
        self.assertIn("not making progress", prompts[3][-1]["content"])
        self.assertEqual(len(result.evidence), 5)

    def test_changed_result_resets_stall_and_late_calls_are_not_executed(self):
        read = tool("read_file", path="index.html")
        result, _ = self.run_steps([[tool("write_file", path="index.html", content="a")], [read], [read],
                                    [tool("write_file", path="index.html", content="b")], [read], [read],
                                    [read], [read], [read, tool("write_file", path="skipped.txt", content="no")]])
        self.assertEqual((result.status, result.turns), ("stalled", 9))
        self.assertNotIn("skipped.txt", dict(self.workspace.files()))

    def test_same_call_with_changing_result_does_not_stall(self):
        class ChangingModel(ScriptedModel):
            def generate_trajectory(inner, messages, **kwargs):
                self.workspace.write_text("index.html", str(len(inner.prompts)))
                return super().generate_trajectory(messages, **kwargs)

        model = ChangingModel([[tool("read_file", path="index.html")]] * 6 + ["done"])
        result = run_agent(model, "Watch this file.", workspace=self.workspace)
        self.assertEqual((result.status, result.turns), ("done", 7))

    def test_stalled_session_is_incomplete(self):
        model = ScriptedModel([[tool("list_files")]] * 5)
        store = SessionStore(self.root / "sessions")
        core = HarnessCore(model, store)
        self.addCleanup(core.shutdown)
        sid = core.create_session("test", "solo")["id"]
        run = core.send_message(sid, "Start")
        self.assertTrue(run["accepted"])
        core.wait(sid, timeout=4.0)
        session = store.open(sid)
        self.assertEqual(session.meta["status"], "incomplete")
        final = next(row for row in session.events() if row["type"] == "run_finished")
        self.assertEqual(final["detail"], "stalled")

    def test_overflow_preserves_order_and_has_a_result_for_every_call(self):
        batch = [tool("write_file", path="log.txt", content=str(i), append=True) for i in range(1, 7)]
        batch.extend([tool("unavailable_tool"), tool("write_file", path="extra.txt", content="omit")])
        result, prompts = self.run_steps([batch, "done"])
        self.assertEqual(result.status, "done")
        self.assertEqual(self.workspace.read_text("log.txt"), "123456")
        self.assertNotIn("extra.txt", dict(self.workspace.files()))
        assistant = next(m for m in prompts[1] if m["role"] == "assistant")
        tool_messages = [m for m in prompts[1] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_messages], [c["id"] for c in assistant["tool_calls"]])
        for message in tool_messages[-2:]:
            self.assertEqual(message["content"], "[SKIPPED] at most 6 tool calls per turn; send it again next turn")

    def test_overflow_for_recovered_text_calls_keeps_result_pairs(self):
        text = "".join(f'<tool_call>{{"name":"write_file","arguments":{{"path":"{i}.txt","content":"ok"}}}}</tool_call>'
                       for i in range(8))
        class RawModel(ScriptedModel):
            def generate_trajectory(self, messages, **kwargs):
                result = super().generate_trajectory(messages, **kwargs)
                if len(self.prompts) == 1:
                    result.content = text
                return result

        model = RawModel(["", "Done"])
        result = run_agent(model, "Write files.", workspace=self.workspace)
        self.assertEqual(result.status, "done")
        messages = model.prompts[1]
        self.assertEqual(len(next(m for m in messages if m["role"] == "assistant")["tool_calls"]), 8)
        self.assertEqual(sum(m.get("content", "").startswith("[SKIPPED]") for m in messages), 2)
        self.assertEqual(len(self.workspace.files()), 6)

    def test_stale_checklist_is_prompted_once_at_final_answer(self):
        works = [[tool("write_file", path=f"{i}.txt", content="ok")] for i in range(1, 25)]
        result, prompts = self.run_steps([[todo("pending")], *works[:9], [todo("in_progress")], *works[9:],
                                          "ready", [todo("done")]])
        self.assertFalse(any("checklist was last updated" in prompt[-1]["content"] for prompt in prompts))
        self.assertIn("bring your checklist in line", prompts[-1][-1]["content"])
        self.assertEqual((result.answer, result.todo[0]["status"]), ("ready", "done"))

    def test_final_checklist_nudge_is_once_and_does_not_block_new_work(self):
        result, prompts = self.run_steps([[todo("pending")], "first answer",
                                         [tool("write_file", path="actual.txt", content="work")], "second answer"])
        self.assertIn("bring your checklist in line", prompts[2][-1]["content"])
        self.assertEqual((result.answer, result.turns), ("second answer", 4))

    def test_checklist_does_not_discard_a_final_answer_at_the_budget_limit(self):
        result, _ = self.run_steps([[todo("pending")], "final answer"], token_budget=24)
        self.assertEqual((result.status, result.answer, result.turns), ("done", "final answer", 2))

    def test_ultra_team_requirement_precedes_checklist_reconciliation(self):
        model = ScriptedModel([[todo("pending")], "trying to end", "still here", [todo("done")]])
        with SessionStore(self.root / "sessions").create("test", "ultra") as session:
            team = Team(session, lambda _: model, RunControl())
            cfg = main_config(team, UltraSettings(max_team_nudges=1, compact_at_tokens=None), require_team=True)
            result = run_agent(model, "Use a team.", cfg, workspace=session.workspace, log=session.sink("main"))
        self.assertIn("explicitly requested team collaboration", model.prompts[2][-1]["content"])
        self.assertIn("bring your checklist in line", model.prompts[3][-1]["content"])
        self.assertEqual((result.answer, result.todo[0]["status"]), ("still here", "done"))

    def test_limit_report_labels_a_stale_checklist(self):
        items = [{"text": "Build the page", "status": "pending"}]
        eight = limit_report("budget", 9, self.workspace, items, [], todo_age=8)
        nine = limit_report("budget", 10, self.workspace, items, [], todo_age=9)
        self.assertIn("Build the page", eight)
        self.assertIn("9 轮没更新", nine)
        self.assertNotIn("Build the page", nine)


class WebFinishTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Workspace(Path(temp.name) / "files")
        self.workspace.write_text("index.html", "original page")
        self.checks = []

    def run_steps(self, steps, verdicts, *, grace=8, task="Build an HTML page with a night mode."):
        original_execute = T.execute
        verdicts = iter(verdicts)

        def execute(name, ctx, args):
            if name == "check_web":
                self.checks.append(dict(args))
                ok = next(verdicts)
                return T.ToolResult("pass" if ok else "broken page", ok=ok)
            return original_execute(name, ctx, args)

        model = ScriptedModel(steps)
        with patch.object(T, "execute", execute):
            result = run_agent(model, task, AgentConfig(web_finish_turns=grace), workspace=self.workspace)
        return result, model

    def test_pass_replay_closes_after_eight_ignored_turns_with_an_answer(self):
        read = [[tool("read_file", path="index.html", start_line=i)] for i in range(1, 9)]
        result, model = self.run_steps([[tool("check_web", path="index.html", animated=True)], *read,
                                        "The page is ready."], [True, True])
        self.assertEqual((result.status, result.turns, result.answer), ("done", 10, "The page is ready."))
        self.assertIn("If it satisfies the user's request", model.prompts[1][-1]["content"])
        self.assertEqual(model.options[-1]["tool_choice"], "none")
        self.assertTrue(self.checks[-1]["animated"])
        self.assertLessEqual(model.options[-1]["max_tokens"], 768)

    def test_probe_pass_does_not_arm_and_repeated_pass_does_not_extend(self):
        result, model = self.run_steps([[tool("check_web", path="probe.html")],
                                        [tool("check_web", path="./index.html", required_ids=["scene"])],
                                        [tool("check_web", path="index.html")],
                                        [tool("read_file", path="index.html")],
                                        [tool("write_file", path="skip.txt", content="skip")]],
                                       [True, True, True, True], grace=2)
        self.assertNotIn("more turns", model.prompts[1][-1]["content"])
        self.assertEqual((result.status, result.turns), ("done", 5))
        self.assertEqual(self.checks[-1]["required_ids"], ["scene"])
        self.assertNotIn("skip.txt", dict(self.workspace.files()))

    def test_failed_final_recheck_keeps_work_open(self):
        result, model = self.run_steps([[tool("check_web", path="index.html")],
                                        [tool("write_file", path="index.html", content="broken")],
                                        [tool("write_file", path="index.html", content="repaired")],
                                        [tool("check_web", path="index.html")], "Repaired."],
                                       [True, False, True], grace=1)
        self.assertIn("failed its final recheck", model.prompts[2][-1]["content"])
        self.assertTrue(all("tool_choice" not in options for options in model.options))
        self.assertEqual((result.status, result.answer), ("done", "Repaired."))

    def test_verbatim_unmet_requirement_gets_one_extension(self):
        reason = "[UNMET] night mode | The button never changes the scene."
        result, model = self.run_steps([[tool("check_web", path="index.html")],
                                        ("[UNMET] visual perfection | The page could look more polished.",
                                         [tool("read_file", path="index.html")]),
                                        (reason, [tool("read_file", path="index.html", start_line=1)]),
                                        (reason, [tool("read_file", path="index.html", start_line=2)]),
                                        [tool("write_file", path="index.html", content="night toggle")], "Ready."],
                                       [True, True], grace=2)
        self.assertEqual((result.status, result.turns), ("done", 6))
        self.assertEqual(model.options[-1]["tool_choice"], "none")


class EditHintTests(unittest.TestCase):
    def test_no_exact_occurrence_shows_whitespace_match_without_editing(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp))
            original = "before\n  let  answer = 42;\nafter\n"
            ws.write_text("page.js", original)
            result = T.execute("edit_file", T.ToolContext(ws),
                               {"path": "page.js", "old": "let answer=42;", "new": "replaced"})
            self.assertFalse(result.ok)
            self.assertIn("after normalizing whitespace", result.text)
            self.assertIn("2    let  answer = 42;", result.text)
            self.assertEqual(ws.read_text("page.js"), original)

    def test_batch_failure_points_to_the_staged_region_but_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp))
            ws.write_text("page.js", "first\nlast line\n")
            result = T.execute("edit_file", T.ToolContext(ws), {"path": "page.js", "edits": [
                {"old": "first", "new": "first\nfunction drawOctopus() {}"},
                {"old": "function drawOctopuss() {}", "new": "updated"},
            ]})
            self.assertFalse(result.ok)
            self.assertIn("edit #2", result.text)
            self.assertIn("Closest matching region", result.text)
            self.assertIn("2  function drawOctopus() {}", result.text)
            self.assertEqual(ws.read_text("page.js"), "first\nlast line\n")
            self.assertLess(len(result.text), 1250)

    def test_multiple_exact_matches_show_start_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp))
            original = "marker\nnew line\nanother\nmarker\nnew line\n"
            ws.write_text("page.js", original)
            result = T.execute("edit_file", T.ToolContext(ws),
                               {"path": "page.js", "old": "marker\nnew line", "new": "x"})
            self.assertIn("Match start lines: 1, 4", result.text)
            self.assertEqual(ws.read_text("page.js"), original)
