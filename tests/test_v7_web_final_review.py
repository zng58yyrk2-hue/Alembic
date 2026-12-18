"""Solo host review through the real workbench/runtime/scheduler and scripted, in-memory engines."""
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

from src.harness import tools as T
from src.harness.agent_loop import AgentConfig
from src.harness.core import HarnessCore
from src.harness.scheduler import SlotScheduler
from src.harness.sessions import SessionStore
from src.harness.visual import Capture
from src.server.app import Workbench
from src.server.runtime import ModelRuntime, RUNTIME_PROFILES, RuntimeLLM, RuntimeSettings, Started
from tests.test_v7_loop_freedom import ScriptedModel, todo, tool
from tests.test_v7_phase3_pixels import scene

TASK = "Build an HTML page with a night mode."
PASS = '{"defects":[],"missing":[],"score":5}'
ISSUES = '{"defects":["labels overlap"],"missing":["night mode"],"score":2}'
CHECK = [tool("check_web", path="./index.html")]


class WebFinalReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = SessionStore(Path(temp.name))
        self.capture = Mock(return_value=Capture([scene(12)], []))
        self.loads = []
        self.checks = []

    def run_page(self, steps, *, profile="turbo", offline=False, fail_switch=False, busy=False,
                 max_turns=30, no_vision=False, fail_restore=False, fail_check=None):
        # A valid screenshot now consumes three independent reviewer replies on the same image.
        model = self.model = ScriptedModel([reply for step in steps
                                           for reply in ([step] * 3 if step in (PASS, ISSUES) else [step])])

        @contextmanager
        def launch(settings, log_dir):
            self.loads.append(settings.profile)
            model.vision_enabled = settings.vision and not no_vision
            yield Started(llm=model)

        settings = RuntimeSettings(profile=profile, **RUNTIME_PROFILES[profile])
        runtime = self.runtime = ModelRuntime(settings, launch)
        self.addCleanup(runtime.release, 3)
        scheduler = SlotScheduler(settings.parallel, settings.ctx_size)
        core = self.core = HarnessCore(RuntimeLLM(runtime), self.store, scheduler=scheduler,
                                       solo_config=AgentConfig(max_turns=max_turns))
        self.addCleanup(core.shutdown)
        if not offline:
            with patch("src.server.app.ThreadingHTTPServer") as http:
                http.return_value.server_address = ("127.0.0.1", 0)
                bench = Workbench(self.store, core=core, runtime=runtime)
            if busy:
                bench.live_sessions = lambda: [sid, "another-session"]
        runtime.start()
        self.assertIsNotNone(runtime.wait_client(timeout=2))
        sid = core.create_session("test", "solo")["id"]
        self.ws = self.store.open(sid).workspace
        self.ws.write_text("index.html", '<script src="main.js"></script>')
        self.ws.write_text("main.js", "document.title='original'")
        original = T.execute
        switch = runtime.set_profile

        def execute(name, ctx, args):
            if name == "check_web":
                self.checks.append(args)
                if len(self.checks) == fail_check:
                    return T.ToolResult("broken", ok=False)
                return T.ToolResult("pass", ok=True, data={"path": args["path"], "passed": True})
            return original(name, ctx, args)

        def change(target, **kwargs):
            if fail_switch or (fail_restore and target == profile):
                raise RuntimeError("reload refused")
            return switch(target, **kwargs)

        with patch("src.harness.core.browser_capturer", return_value=self.capture), \
                patch.object(T, "execute", execute), patch.object(runtime, "set_profile", side_effect=change):
            core.send_message(sid, TASK)
            result = core.wait(sid, timeout=6)
        self.events = core.events(sid)
        self.assertEqual(result["status"], "done", self.events[-1])
        self.reviews = [e for e in self.events if e["type"] == "web_final_review"]
        self.assertEqual(len(self.reviews), 1)
        self.assertEqual([e["type"] for e in self.events].count("answer"), 1)
        self.review = self.reviews[0]
        return next(e["text"] for e in self.events if e["type"] == "answer")

    def test_direct_answer_uses_original_request_fresh_page_and_one_image(self):
        write = [tool("write_file", path="main.js", content="document.title='edited'")]
        answer = self.run_page([CHECK, write, "Ready", PASS])
        self.assertEqual((answer, self.review["status"]), ("Ready", "passed"))
        self.assertEqual(self.runtime.settings.profile, "turbo")
        self.assertIn("edited", self.capture.call_args.args[0])
        prompt = self.model.prompts[-1]
        self.assertEqual(len(prompt), 2)
        text, image = prompt[-1]["content"]
        self.assertIn(TASK, text["text"])
        self.assertNotIn("Host note", text["text"])
        self.assertEqual(image["type"], "image_url")
        self.assertIn("deadline_monotonic", self.model.options[-1])

    def test_same_sheet_three_times_even_with_a_low_score(self):
        low = '{"defects":[],"missing":[],"score":1}'
        mid = '{"defects":[],"missing":[],"score":3}'
        top = '{"defects":[],"missing":[],"score":4}'
        self.assertEqual(self.run_page([CHECK, "Ready", top, low, mid]), "Ready")
        self.assertEqual(self.review["score"], 3)
        self.assertEqual(self.review["scores"], [4, 1, 3])
        self.assertEqual(self.review["status"], "passed")
        self.capture.assert_called_once()
        self.assertEqual([o["seed"] for o in self.model.options[-3:]], [7, 17, 27])
        self.assertEqual(self.model.prompts[-3], self.model.prompts[-1])
        self.assertEqual(self.model.prompts[-2], self.model.prompts[-1])

    def test_missing_and_defects_restore_then_repair_only_once(self):
        write = [tool("write_file", path="index.html", content="fixed")]
        answer = self.run_page([CHECK, "candidate", ISSUES, write, CHECK, "Fixed", PASS], profile="balanced")
        self.assertEqual((answer, self.review["status"]), ("Fixed", "repair"))
        self.assertIsNotNone(self.runtime.wait_client(timeout=2))
        self.assertEqual(self.loads, ["balanced", "vision", "balanced", "vision", "balanced"])
        self.assertEqual(self.core.scheduler.n_slots, 5)
        self.assertEqual(self.ws.read_text("index.html"), "fixed")
        note = self.model.prompts[5][-1]["content"]
        self.assertIn("labels overlap", note)
        self.assertIn("night mode", note)
        self.assertEqual(self.capture.call_count, 2)
        self.assertEqual(sum(o["branch_id"] == "visual_review" for o in self.model.options), 6)
        answer_event = next(e for e in self.events if e["type"] == "answer")
        self.assertEqual(answer_event["review_scores"], [5, 5, 5])

    def test_window_expiry_repairs_are_bounded_even_with_extension_request(self):
        read = [[tool("read_file", path="index.html", start_line=i)] for i in range(1, 9)]
        extra = [("[UNMET] night mode | not visible", row) for row in read[:4]]
        answer = self.run_page([CHECK, *read, "candidate", ISSUES, *extra, "Final"], profile="vision")
        self.assertEqual((answer, self.loads), ("Final", ["vision"]))
        self.assertEqual(len(self.checks), 3)
        self.assertEqual(self.model.options[9]["tool_choice"], "none")
        self.assertNotIn("tool_choice", self.model.options[13])
        self.assertEqual(self.model.options[-1]["tool_choice"], "none")
        self.assertEqual(self.review["due_turn"], self.review["turn"] + 4)
        self.capture.assert_called_once()

    def test_checklist_reconciliation_also_reviews(self):
        answer = self.run_page([[todo("pending")], CHECK, "Ready", [todo("done")], PASS], profile="vision")
        self.assertEqual((answer, self.review["status"]), ("Ready", "passed"))

    def test_recovered_web_check_keeps_the_original_repair_deadline(self):
        fix = [tool("write_file", path="index.html", content="recovered")]
        answer = self.run_page([CHECK, "candidate", ISSUES, CHECK, fix, CHECK,
                                [tool("list_files")], "Fixed", PASS], profile="vision", fail_check=2)
        self.assertEqual(answer, "Fixed")
        self.assertEqual(self.model.options[-4]["tool_choice"], "none")
        self.assertEqual(len(self.checks), 4)
        self.assertEqual(sum(e["type"] == "web_finish_window" for e in self.events), 1)

    def test_no_room_for_repair_preserves_answer(self):
        self.assertEqual(self.run_page([CHECK, "Ready"], max_turns=2), "Ready")
        self.capture.assert_not_called()
        self.assertEqual(self.review["reason"], "no_budget")

    def test_offline_no_capture_even_on_vision(self):
        self.assertEqual(self.run_page([CHECK, "Ready"], offline=True, profile="vision"), "Ready")
        self.capture.assert_not_called()
        self.assertEqual(self.review["reason"], "no_workbench")

    def test_capture_failure_skips_before_switch(self):
        self.capture.side_effect = RuntimeError("browser failed")
        self.assertEqual(self.run_page([CHECK, "Ready"]), "Ready")
        self.assertEqual((self.review["reason"], self.loads), ("capture_failed", ["turbo"]))

    def test_other_chat_prevents_switch(self):
        self.assertEqual(self.run_page([CHECK, "Ready"], busy=True), "Ready")
        self.assertEqual((self.review["reason"], self.loads), ("vision_unavailable", ["turbo"]))

    def test_switch_refused(self):
        self.assertEqual(self.run_page([CHECK, "Ready"], fail_switch=True), "Ready")
        self.assertEqual((self.review["status"], self.review["reason"]), ("skipped", "switch_failed"))

    def test_loaded_engine_has_no_vision(self):
        self.assertEqual(self.run_page([CHECK, "Ready"], no_vision=True), "Ready")
        self.assertEqual(self.review["reason"], "vision_unavailable")
        self.assertEqual(self.runtime.settings.profile, "turbo")

    def test_restore_refused_never_sends_long_history_to_vision(self):
        self.assertEqual(self.run_page([CHECK, "Ready", ISSUES], fail_restore=True), "Ready")
        self.assertEqual(self.review["reason"], "restore_failed")

    def test_unreadable_review_skips(self):
        self.assertEqual(self.run_page([CHECK, "Ready", "??"]), "Ready")
        self.assertEqual(self.review["reason"], "unreadable")

    def test_reviewer_exception_restores_and_preserves_answer(self):
        with patch("src.server.app.review_sheet", side_effect=TimeoutError):
            self.assertEqual(self.run_page([CHECK, "Ready"]), "Ready")
        self.assertEqual(self.runtime.settings.profile, "turbo")
        self.assertEqual(self.review["reason"], "review_failed")

    def test_malformed_lists_do_not_become_a_pass_or_single_character_defects(self):
        self.assertEqual(self.run_page([CHECK, "Ready", '{"defects":"bad"}'], profile="vision"), "Ready")
        self.assertEqual(self.review["reason"], "unreadable")


class ActionableIssueTests(unittest.TestCase):
    def test_items_a_default_view_cannot_show_are_dropped(self):
        from src.harness.visual import actionable
        kept = actionable(["Tentacles lack visible suckers", "Sunset lighting mode not demonstrated in any frame",
                           "Sound effect interaction feedback not visible", "落日/夜骑 (only 晴天 shown)",
                           "Octopus arms do not grip the handlebars"])
        self.assertEqual(kept, ["Tentacles lack visible suckers", "Octopus arms do not grip the handlebars"])
