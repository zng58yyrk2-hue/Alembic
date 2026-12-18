"""Review regressions with no listeners, network requests, or real model."""
import io
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.core.deepconf import TrajectoryResult
from src.harness.agent_loop import RunControl
from src.harness.dispatch import SubTask, WorkOrder
from src.harness.sessions import SessionStore
from src.harness.team import Team
from src.server.app import Workbench, _handler
from src.server.runtime import ModelRuntime, RuntimeSettings, Started


class WorkbenchReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = SessionStore(self.root / "sessions")
        self.core = Mock()
        self.core.btw.busy = False
        self.core.list_sessions.return_value = []
        self.core.send_message.return_value = {"accepted": True}
        self.core.edit_message.return_value = {"accepted": True}
        self.runtime = ModelRuntime(RuntimeSettings(), Mock(side_effect=AssertionError("should not launch")),
                                    log_dir=self.root / "logs")
        # Only test HTTP routing here. Real profile switching still updates the real settings.
        self.runtime.start = Mock()
        with patch("src.server.app.ThreadingHTTPServer", return_value=SimpleNamespace(server_address=("", 12345))):
            self.app = Workbench(self.store, core=self.core, runtime=self.runtime)

    def session(self, mode="quick"):
        session = self.store.create("review fixture", mode)
        self.addCleanup(session.close)
        return session

    def call(self, route, body=None):
        handler = object.__new__(_handler(self.app))
        data = b"" if body is None else json.dumps(body).encode()
        method = "GET" if body is None else "POST"
        request = (f"{method} {route} HTTP/1.1\r\nHost: localhost:{self.app.port}\r\n"
                   f"Authorization: Bearer {self.app.token}\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n")
        handler.rfile = io.BytesIO(request.encode() + data)
        handler.wfile = io.BytesIO()
        handler.handle_one_request()
        headers, _, payload = handler.wfile.getvalue().partition(b"\r\n\r\n")
        status = int(headers.split()[1])
        return status, json.loads(payload) if b"Content-Type: application/json" in headers else payload

    def test_preview_inlines_vendor_and_local_scripts(self):
        session = self.session()
        workspace = session.workspace
        workspace.write_text("index.html", '<script src="vendor/three.js"></script>\n<script src="app.js"></script>')
        vendor = self.root / "vendor"
        vendor.mkdir()
        (vendor / "three.js").write_text('window.fixtureThree = "offline-vendor";', encoding="utf-8")
        workspace.write_text("app.js", 'window.fixtureApp = "local-app";')
        status, preview = self.call(f"/api/sessions/{session.id}/preview", {"path": "index.html"})
        self.assertEqual(status, 200)
        with patch("src.harness.web_vendor.VENDOR_DIR", vendor):
            status, page = self.call(preview["url"])
        self.assertEqual(status, 200)
        self.assertIn(b'window.fixtureThree = "offline-vendor";', page)
        self.assertIn(b'window.fixtureApp = "local-app";', page)
        self.assertLess(page.index(b"fixtureThree"), page.index(b"fixtureApp"))
        self.assertNotIn(b'src="vendor/three.js"', page)
        self.assertNotIn(b'src="app.js"', page)

    def test_edit_preserving_original_images_switches_to_vision(self):
        session = self.session()
        edit = session.append("user_message", agent="host", text="original",
                              attachments=[{"path": "_attachments/photo.png", "mime": "image/png"}])
        status, reply = self.call(f"/api/sessions/{session.id}/edit", {"seq": edit["seq"], "text": "edited"})
        self.assertEqual(status, 202)
        self.assertEqual(reply["profile_switch"]["from"], "balanced")
        self.assertEqual(reply["profile_switch"]["to"], "vision")
        self.assertEqual(reply["profile_switch"]["reason"], "images need Vision")
        self.assertEqual(self.runtime.settings.profile, "vision")
        self.assertIsNone(self.core.edit_message.call_args.kwargs["images"])

    def test_short_text_followup_in_workspace_with_images_switches_to_vision(self):
        session = self.session()
        session.workspace.write_bytes("_attachments/photo.png", b"fixture")
        session.append("model_turn", agent="quick", prompt_tokens=1000, cached_tokens=500)
        status, reply = self.call(f"/api/sessions/{session.id}/message", {"text": "What stood out?"})
        self.assertEqual(status, 202)
        self.assertEqual(reply["profile_switch"]["to"], "vision")
        self.assertEqual(reply["profile_switch"]["reason"], "this chat holds images")
        self.assertIsNone(self.core.send_message.call_args.kwargs["images"])

    def test_ultra_rejects_images_before_dispatch(self):
        session = self.session("ultra")
        status, reply = self.call(f"/api/sessions/{session.id}/message", {"text": "describe this",
                                  "images": ["data:image/png;base64,AA=="]})
        self.assertEqual(status, 409)
        self.assertIn("cannot read images", reply["error"])
        self.assertEqual(self.runtime.settings.profile, "balanced")
        self.core.send_message.assert_not_called()
        self.runtime.start.assert_not_called()


class RuntimeReviewTests(unittest.TestCase):
    def test_switch_during_start_never_publishes_stale_client(self):
        old_entered, allow_old, new_entered = (threading.Event() for _ in range(3))
        old_exited, allow_new = threading.Event(), threading.Event()

        @contextmanager
        def launcher(settings, log_dir):
            client = SimpleNamespace(profile=settings.profile, ctx_size=settings.ctx_size, vision=settings.vision)
            try:
                if client.profile == "balanced":
                    old_entered.set()
                    if not allow_old.wait(3):
                        raise RuntimeError("old launcher fixture timed out")
                else:
                    new_entered.set()
                    if not allow_new.wait(3):
                        raise RuntimeError("new launcher fixture timed out")
                yield Started(llm=client)
            finally:
                if client.profile == "balanced":
                    old_exited.set()

        with tempfile.TemporaryDirectory() as tmp:
            runtime = ModelRuntime(RuntimeSettings(), launcher, log_dir=Path(tmp))
            try:
                runtime.start()
                self.assertTrue(old_entered.wait(2))
                runtime.set_profile("vision")
                allow_old.set()
                self.assertTrue(new_entered.wait(2))
                self.assertTrue(old_exited.is_set())
                self.assertEqual(runtime.scheduler_model_state(), (False, 0))
                allow_new.set()
                client = runtime.wait_client(timeout=2)
                self.assertIsNotNone(client)
                self.assertEqual((client.profile, client.ctx_size, client.vision), ("vision", 65536, True))
                self.assertEqual(runtime.scheduler_model_state(), (True, 1))
            finally:
                allow_old.set()
                allow_new.set()
                runtime.release(timeout=3)


class TeamReviewTests(unittest.TestCase):
    def test_member_warning_asks_for_submit_report(self):
        observed = []

        def generate(messages, **kwargs):
            observed.append([m["content"] for m in messages if m["role"] == "tool"])
            number = len(observed)
            name, args = ("list_files", {}) if number < 5 else (
                "submit_report", {"status": "done", "summary": "Inspected the workspace"}
            )
            return TrajectoryResult(
                branch_id=kwargs["branch_id"], content="", reasoning="", wall_s=0.0, ttft_s=0.0,
                prompt_tokens=100, reasoning_tokens=0, content_tokens=0, total_gen_tokens=8,
                finish_reason="tool_calls", mean_conf=0.0, min_group_conf_64=0.0, tail_conf_10pct=0.0,
                mean_chosen_lp=0.0, tool_calls=[
                    {"id": f"call_{number}", "type": "function",
                     "function": {"name": name, "arguments": json.dumps(args)}}
                ],
            )

        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp))
            with store.create("team review", "ultra") as session:
                client = SimpleNamespace(generate_trajectory=generate)
                team = Team(session, lambda _: client, RunControl(), sub_max_turns=7,
                            sub_compact_at_tokens=None)
                task = SubTask("worker", "Inspect the workspace", ["answer.txt"], [], "low")
                team.spawn(WorkOrder("BRIEF.md", "Inspect the workspace", [task]))
                self.assertEqual(team.members["worker"].report["status"], "done")
                self.assertEqual(len(observed), 5)
                notes = [text for text in observed[4] if "only 3 turns are left" in text]
                self.assertEqual(len(notes), 1)
                self.assertIn("call submit_report", notes[0])
                self.assertNotIn("reply without tool calls", notes[0])
