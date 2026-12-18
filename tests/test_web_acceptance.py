import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src.harness.visual import Capture, entry_sheet, intro_button
from src.harness.workspace import Workspace
from tests.test_v7_phase3_pixels import scene


class IntroTests(unittest.TestCase):
    def test_start_on_overlay_only(self):
        button = '<button id="ride">开始骑行</button>'
        self.assertIsNone(intro_button(button))
        self.assertIsNone(intro_button('<div class="intro"></div>' + button))
        self.assertIsNone(intro_button('<div class="intro">' + button * 2 + '</div>'))
        self.assertIsNone(intro_button('<div class="intro">' + button.replace("骑行", "/暂停") + '</div>'))
        self.assertIsNone(intro_button('<script>let a=\'<div class="intro">' + button + "</div>'</script>"))
        self.assertEqual(intro_button('<dialog><button id="go"><span>Start game</span></button></dialog>'), "go")

    def test_click_schedule_and_source_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp))
            page = '<div id="intro"><button id="ride">开始骑行</button></div>'
            ws.write_text("demo.html", page)
            capture = Mock(return_value=Capture([scene(1)], []))
            self.assertTrue(entry_sheet(ws, capture, "demo.html"))
            self.assertEqual(ws.read_text("demo.html"), page)
            self.assertEqual(capture.call_args.kwargs["clicks"], ((600, "ride"),))
            self.assertGreater(min(capture.call_args.args[1]), 0.6)


class IntegrationTests(unittest.TestCase):
    def run_steps(self, steps, task="Build a website", broken=False):
        from unittest.mock import patch
        from src.harness import tools
        from src.harness.agent_loop import AgentConfig, run_agent
        from tests.test_v7_loop_freedom import ScriptedModel
        original = tools.execute
        model = ScriptedModel(steps)
        checks = []
        review = Mock(return_value={"ok": True, "defects": [], "missing": []})

        def execute(name, ctx, args):
            if name == "check_web":
                checks.append(args)
                ok = not (broken and len(checks) == 2)
                return tools.ToolResult("pass" if ok else "broken", ok=ok)
            return original(name, ctx, args)

        with tempfile.TemporaryDirectory() as tmp, patch.object(tools, "execute", execute):
            res = run_agent(model, task, AgentConfig(web_finish_turns=3, web_final_review=review),
                            workspace=Workspace(Path(tmp) / "files"))
        return res, model, checks, review

    def test_three_module_reminder_once_until_real_check(self):
        from tests.test_v7_loop_freedom import tool
        def write(path):
            return [tool("write_file", path=path, content="// example")]
        steps = [write("index.html"), write("_scratch/probe.js"), write("a.js"), write("b.js"),
                 [tool("check_web", path="_scratch/probe.html")], write("c.js"),
                 [tool("check_web", path="index.html", intermediate=True)],
                 write("d.js"), write("e.js"), write("f.js"), "Done"]
        result, model, checks, review = self.run_steps(steps)
        notes = [i for i, p in enumerate(model.prompts) if "Wire the latest" in str(p[-1])]
        self.assertEqual(notes, [4, 10])
        self.assertEqual(len(checks), 3)
        self.assertTrue(review.called)
        self.assertEqual(result.answer, "Done")
        self.assertFalse(any("Wire the latest" in str(p) for p in self.run_steps(steps, "Make a library")[1].prompts))

    def test_early_check_does_not_close_after_three_more_turns(self):
        from tests.test_v7_loop_freedom import tool
        steps = [[tool("check_web", path="index.html", intermediate=True)],
                 *[[tool("list_files", path=str(i))] for i in range(5)],
                 [tool("check_web", path="index.html")], "Done"]
        result, model, checks, review = self.run_steps(steps)
        self.assertEqual(result.answer, "Done")
        self.assertEqual(len(checks), 2)
        self.assertFalse(any(o.get("tool_choice") == "none" for o in model.options))
        self.assertEqual(review.call_count, 1)

    def test_append_and_failed_handoff(self):
        from tests.test_v7_loop_freedom import tool
        steps = [[tool("write_file", path="app.js", content="a\n"*230)],
                 [tool("write_file", path="app.js", append=True, content="b\n"*190)],
                 [tool("check_web", path="index.html", intermediate=True)], "Ready",
                 [tool("check_web", path="index.html")], "Done"]
        result, model, checks, review = self.run_steps(steps, broken=True)
        self.assertIn("Wire the latest", str(model.prompts[2][-1]))
        self.assertIn("broken", str(model.prompts[4][-1]))
        self.assertEqual(result.answer, "Done")
        self.assertEqual(review.call_count, 1)


class EvidenceTests(unittest.TestCase):
    def test_bare_score_does_not_certify_the_page(self):
        from src.harness.web_acceptance import consensus, evidence, requirements, visual_items
        items = requirements("生成网页。绿树、草地、晴天/落日/夜间切换和音效互动，暂停，id=clock。")
        self.assertIn("落日切换", items)
        allowed = visual_items(items)
        self.assertNotIn("音效互动", allowed.values())
        a, b = [str(items.index(v)+1) for v in ("绿树", "草地")]
        votes = [dict(ok=True, score=4, visible={a:"tree on left", b:"grass at bottom"}),
                 dict(ok=True, score=1, visible={a:"tree beside path", b:"not visible"}),
                 dict(ok=True, score=3, visible={"900":"yes"})]
        verdict = consensus(votes, allowed)
        self.assertEqual(verdict["score"], 3)
        self.assertEqual(list(verdict["visible"]), [a])
        checked = dict(passed=True, verified=["pause"], page_ids=["clock"])
        rows = evidence(items, "x.html", checked, verdict)
        self.assertEqual({r["item"] for r in rows if r["ok"]}, {"x.html", "绿树", "暂停", "id=clock"})
        self.assertFalse(consensus(votes[:2], allowed)["ok"])
        self.assertFalse(consensus([*votes[:2], dict(ok=True, score=True)], allowed)["ok"])

    def test_no_fake_proof_for_behavior_or_unchecked_pause(self):
        from src.harness.web_acceptance import evidence
        items = ["sound", "暂停", "id=missing", "animation"]
        rows = evidence(items, "x.html", dict(passed=True, verified=["motion"]),
                        {"ok": True, "visible": {"1": ["speaker", "speaker"]}})
        self.assertEqual([r["ok"] for r in rows], [True, False, False, False, True])
