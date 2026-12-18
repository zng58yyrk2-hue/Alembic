"""Vision profile (2-slot 64K), safe image attachments, cross-profile continuity, and visual reviewer caps."""
from __future__ import annotations

import base64
import http.client
import json
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness.attachments import (  # noqa: E402
    content_as_text,
    materialize_messages_for_model,
    read_attachment_data_url,
    user_content_with_attachments,
    validate_and_save_images,
)
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.scheduler import SlotScheduler  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.harness.visual import compare_sheets, review_sheet  # noqa: E402
from src.harness.workspace import Workspace, WorkspaceError  # noqa: E402
from src.server.app import Workbench  # noqa: E402
from src.server.runtime import (  # noqa: E402
    RUNTIME_PROFILES,
    ModelRuntime,
    RuntimeLLM,
    RuntimeSettings,
    default_slot_warmup,
    url_launcher,
)
from src.verifiers import pixels as P  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402
from tests.test_v7_phase3_pixels import scene  # noqa: E402

# Minimal valid image byte headers for each supported MIME type
VALID_PNG = scene(20)
VALID_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
VALID_GIF = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;"
VALID_WEBP = b"RIFF\x14\x00\x00\x00WEBPVP8 \x08\x00\x00\x000\x01\x00\x9d\x01*\x01\x00"


def _data_url(mime: str, raw: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


class AttachmentUnitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ws = Workspace(Path(self.tmp.name) / "files")

    def test_valid_images_save_and_roundtrip(self):
        saved = validate_and_save_images(self.ws, [
            {"data_url": _data_url("image/png", VALID_PNG), "name": "chart.png"},
            {"data_url": _data_url("image/jpeg", VALID_JPEG), "name": "photo.jpg"},
            {"data_url": _data_url("image/webp", VALID_WEBP), "name": "clip.webp"},
            {"data_url": _data_url("image/gif", VALID_GIF), "name": "anim.gif"},
        ])
        self.assertEqual(len(saved), 4)
        for item, raw in zip(saved, (VALID_PNG, VALID_JPEG, VALID_WEBP, VALID_GIF)):
            self.assertTrue(item["path"].startswith("_attachments/img_"))
            url = read_attachment_data_url(self.ws, item["path"])
            self.assertEqual(url, _data_url(item["mime"], raw))
        # Workspace text snapshot must ignore _attachments/ binaries
        self.ws.write_text("hello.txt", "world")
        self.assertEqual(self.ws.snapshot(), {"hello.txt": "world"})

    def test_rejects_spoofed_magic_bytes_count_and_traversal(self):
        spoof = _data_url("image/png", b"<html><script>alert(1)</script></html>")
        with self.assertRaises(WorkspaceError):
            validate_and_save_images(self.ws, [{"data_url": spoof, "name": "bad.png"}])

        png_item = {"data_url": _data_url("image/png", VALID_PNG), "name": "ok.png"}
        with self.assertRaises(WorkspaceError):
            validate_and_save_images(self.ws, [png_item] * 5)

        self.ws.write_text("secret.txt", "top secret")
        with self.assertRaises(WorkspaceError):
            read_attachment_data_url(self.ws, "secret.txt")
        with self.assertRaises(WorkspaceError):
            read_attachment_data_url(self.ws, "_attachments/../secret.txt")

    def test_materialize_for_vision_and_non_vision_fallback(self):
        saved = validate_and_save_images(self.ws, [{"data_url": _data_url("image/png", VALID_PNG), "name": "ui.png"}])
        content = user_content_with_attachments("Check this layout", saved)
        flat = content_as_text(content)
        self.assertIn("Check this layout", flat)
        self.assertIn("[Attached image: ui.png", flat)

        msgs = [{"role": "user", "content": content}]
        vision_msgs = materialize_messages_for_model(msgs, self.ws, vision_enabled=True)
        parts = vision_msgs[0]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "image_url"])
        self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))

        text_msgs = materialize_messages_for_model(msgs, self.ws, vision_enabled=False)
        self.assertIsInstance(text_msgs[0]["content"], str)
        self.assertIn("Check this layout", text_msgs[0]["content"])
        self.assertIn("vision is off", text_msgs[0]["content"])


class VisionProfileTests(unittest.TestCase):
    def test_vision_profile_preset_and_warmup(self):
        import threading
        vp = RUNTIME_PROFILES["vision"]
        self.assertEqual(vp["ctx_size"], 65536)
        self.assertEqual(vp["parallel"], 2)
        self.assertEqual(vp["kv_type"], "q4_0")
        self.assertTrue(vp["vision"])
        self.assertEqual(vp["cache_ram_mib"], 512)
        self.assertEqual(vp["compact_at_tokens"], 42000)
        self.assertEqual(vp["spec_type"], "ngram-mod")
        self.assertFalse(RUNTIME_PROFILES["balanced"]["vision"])
        self.assertFalse(RUNTIME_PROFILES["turbo"]["vision"])

        # Vision and Turbo warm SOLO_SYSTEM; Balanced warms MAIN_SYSTEM
        seen = {}
        for prof in ("vision", "turbo", "balanced"):
            fake_cli = mock.Mock()
            default_slot_warmup(fake_cli, threading.Event(), profile=prof)
            seen[prof] = fake_cli.warm_slot_prefix.call_args[0][0][0]["content"]
        self.assertEqual(seen["vision"], seen["turbo"])
        self.assertNotEqual(seen["vision"], seen["balanced"])

    def test_visual_reviewer_sets_bounded_reasoning_caps(self):
        seen_calls = []

        def fake_gen(messages, **kwargs):
            seen_calls.append(kwargs)
            return mock.Mock(content='{"defects": [], "missing": [], "motion_ok": true, "score": 5}',
                             aborted=False, infra_error=None, finish_reason="stop")

        llm = mock.Mock(vision_enabled=True)
        llm.generate_trajectory.side_effect = fake_gen
        sheet = P.contact_sheet([scene(20)])
        v = review_sheet(llm, "test", sheet)
        self.assertTrue(v["ok"], v)
        self.assertIsNotNone(seen_calls[0]["reasoning_cap"])
        self.assertGreater(seen_calls[0]["reasoning_cap"], 0)
        self.assertGreater(seen_calls[0]["answer_budget_on_force"], 0)
        self.assertGreaterEqual(seen_calls[0]["max_tokens"], seen_calls[0]["reasoning_cap"] + seen_calls[0]["answer_budget_on_force"])

        seen_calls.clear()
        llm.generate_trajectory.side_effect = lambda messages, **kw: (
            seen_calls.append(kw) or mock.Mock(content="1", aborted=False, infra_error=None)
        )
        compare_sheets(llm, "test", sheet, P.contact_sheet([scene(60)]))
        self.assertEqual(len(seen_calls), 2)
        for kw in seen_calls:
            self.assertIsNotNone(kw["reasoning_cap"])
            self.assertGreater(kw["answer_budget_on_force"], 0)


class VisionWorkbenchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.seen_bodies = []

        def respond(body):
            self.seen_bodies.append(body)
            last_user = ""
            has_img = False
            for m in reversed(body.get("messages", [])):
                if m.get("role") == "user":
                    c = m.get("content")
                    if isinstance(c, list):
                        has_img = any(p.get("type") == "image_url" for p in c)
                        last_user = " ".join(p.get("text", "") for p in c if p.get("type") == "text")
                    else:
                        last_user = str(c or "")
                    break
            reply = f"SAW_IMAGE={has_img} TEXT={last_user[:40]}"
            return {"content": reply, "delay": 0.0, "chunk_delay": 0.0, "content_delay": 0.0}

        self.fake = FakeLlamaServer(respond=respond, n_slots=5).__enter__()
        self.addCleanup(self.fake.__exit__, None, None, None)
        self.store = SessionStore(Path(self.tmp.name) / "ws")
        self.runtime = ModelRuntime(
            RuntimeSettings(profile="balanced", **RUNTIME_PROFILES["balanced"]),
            url_launcher(self.fake.base_url, kind="local"),
            log_dir=Path(self.tmp.name) / "logs",
            memory_probe=lambda: 50,
        )
        self.core = HarnessCore(RuntimeLLM(self.runtime), self.store, scheduler=SlotScheduler(5, 196608))
        self.addCleanup(self.core.shutdown, 10)
        self.bench = Workbench(self.store, core=self.core, runtime=self.runtime).start()
        self.addCleanup(self.bench.stop)
        self.addCleanup(self.runtime.release, 10)
        self.host = f"127.0.0.1:{self.bench.port}"
        self.runtime.start()
        self.assertIsNotNone(self.runtime.wait_client(timeout=10))

    def call(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.bench.port, timeout=15)
        headers = {"Host": self.host, "Authorization": f"Bearer {self.bench.token}"}
        data = None if body is None else json.dumps(body).encode()
        if data is not None:
            headers["Content-Type"] = "application/json"
        conn.request("GET" if data is None else "POST", path, body=data, headers=headers)
        res = conn.getresponse()
        payload = res.read()
        conn.close()
        return res, json.loads(payload)

    def wait_done(self, sid, timeout=20):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            rows = {r["id"]: r for r in self.call("/api/sessions")[1]}
            if not rows[sid]["live"] and rows[sid]["status"] not in ("running", "idle"):
                return rows[sid]
            time.sleep(0.1)
        raise AssertionError("session did not finish")

    def test_vision_guards_send_attachment_fetch_and_cross_profile_followup(self):
        png_url = _data_url("image/png", VALID_PNG)
        _, meta = self.call("/api/sessions", {"mode": "quick", "title": "vision test"})
        sid = meta["id"]

        # 1. Images while in Balanced: the engine moves to Vision by itself and the message goes through
        res, body = self.call(f"/api/sessions/{sid}/message", {
            "text": "what is this?", "effort": "low", "web_search": False,
            "images": [{"data_url": png_url, "name": "demo.png"}],
        })
        self.assertEqual(res.status, 202)
        self.assertEqual(body["profile_switch"]["to"], "vision")
        self.wait_done(sid)
        self.assertTrue(self.runtime.settings.vision)

        # 2. Ultra cannot read images at all: a clear refusal, no engine switch
        _, ultra_meta = self.call("/api/sessions", {"mode": "ultra", "title": "u"})
        res, err = self.call(f"/api/sessions/{ultra_meta['id']}/message", {
            "text": "build app", "images": [{"data_url": png_url, "name": "x.png"}]})
        self.assertEqual(res.status, 409)
        self.assertIn("cannot read images", err["error"])
        self.assertEqual(self.runtime.settings.profile, "vision")

        # 3. Max needs 5 slots: it moves to Balanced, and the next image moves back to Vision
        res, body = self.call(f"/api/sessions/{sid}/message", {"text": "think max", "effort": "max",
                                                               "web_search": False})
        self.assertEqual(res.status, 202)
        self.assertEqual(body["profile_switch"]["to"], "balanced")
        self.wait_done(sid)
        self.assertIsNotNone(self.runtime.wait_client(timeout=10))

        # 4. Send image-only message in Vision mode
        res, _ = self.call(f"/api/sessions/{sid}/message", {
            "text": "",
            "effort": "low",
            "web_search": False,
            "images": [{"data_url": png_url, "name": "chart.png"}],
        })
        self.assertEqual(res.status, 202)
        self.wait_done(sid)

        # Model received real image_url
        self.assertTrue(any(
            isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
            for b in self.seen_bodies for m in b.get("messages", [])
        ))

        # Events store lightweight metadata (no raw base64 blob)
        _, events = self.call(f"/api/sessions/{sid}/events")
        user_ev = next(e for e in events if e["type"] == "user_message")
        self.assertEqual(len(user_ev["attachments"]), 1)
        att_path = user_ev["attachments"][0]["path"]
        self.assertNotIn("data:image/png;base64", json.dumps(events))

        # Authenticated /attachment endpoint serves exact image and blocks traversal
        res, att_data = self.call(f"/api/sessions/{sid}/attachment?path={att_path}")
        self.assertEqual(res.status, 200)
        self.assertEqual(att_data["data_url"], png_url)
        res_bad, _ = self.call(f"/api/sessions/{sid}/attachment?path=../meta.json")
        self.assertEqual(res_bad.status, 400)

        # 4b. Editing that user message without passing images preserves existing attachments
        res_edit, _ = self.call(f"/api/sessions/{sid}/edit", {
            "seq": user_ev["seq"],
            "text": "updated caption",
            "effort": "low",
            "web_search": False,
        })
        self.assertEqual(res_edit.status, 202)
        self.wait_done(sid)
        _, events2 = self.call(f"/api/sessions/{sid}/events")
        edited_ev = next(e for e in events2 if e["type"] == "user_message")
        self.assertEqual(edited_ev["text"], "updated caption")
        self.assertEqual(len(edited_ev["attachments"]), 1)
        self.assertEqual(edited_ev["attachments"][0]["path"], att_path)

        # 5. A text-only follow-up in the same short image chat switches back to Vision.
        res, _ = self.call("/api/model/profile", {"profile": "balanced"})
        self.assertIn(res.status, (200, 202))
        self.assertIsNotNone(self.runtime.wait_client(timeout=10))
        before_calls = len(self.seen_bodies)
        res, body = self.call(f"/api/sessions/{sid}/message", {
            "text": "follow up question",
            "effort": "low",
            "web_search": False,
        })
        self.assertEqual(res.status, 202)
        self.assertEqual(body["profile_switch"]["to"], "vision")
        self.wait_done(sid)
        followup_body = self.seen_bodies[before_calls]
        self.assertEqual(followup_body["messages"][-1]["content"], "follow up question")
        self.assertIn({"type": "image_url", "image_url": {"url": png_url}}, [
            part for message in followup_body["messages"] if isinstance(message.get("content"), list)
            for part in message["content"]
        ])

        # 6. Above the auto-switch threshold, Balanced keeps history as a text note.
        res, _ = self.call("/api/model/profile", {"profile": "balanced"})
        self.assertIn(res.status, (200, 202))
        self.assertIsNotNone(self.runtime.wait_client(timeout=10))
        self.assertGreater(self.store.open(sid).context_usage()[-1]["prompt_tokens"], 0)
        before_calls = len(self.seen_bodies)
        with mock.patch("src.server.auto_profile.CHEAP_SWITCH_TOKENS", 0):
            res, body = self.call(f"/api/sessions/{sid}/message", {"text": "long chat follow-up", "effort": "low"})
        self.assertEqual(res.status, 202)
        self.assertNotIn("profile_switch", body)
        self.wait_done(sid)
        self.assertEqual(self.runtime.settings.profile, "balanced")
        history = [message["content"] for message in self.seen_bodies[before_calls]["messages"]]
        self.assertEqual(history[-1], "long chat follow-up")
        self.assertTrue(all(isinstance(content, str) for content in history))
        self.assertTrue(any("[Attached image: demo.png" in content and "vision is off" in content for content in history))

    def test_frontend_vision_hooks_and_security_redline(self):
        html = (ROOT / "web/index.html").read_text(encoding="utf-8")
        app_js = (ROOT / "web/app.js").read_text(encoding="utf-8")
        for token in ('id="attach-strip"', 'id="btn-attach"', 'id="attach-input"', 'id="lightbox"',
                      'id="model-profile" class="accel-tag profile-btn hidden"'):
            self.assertIn(token, html)
        self.assertIn('"vision"', app_js)
        self.assertIn("SAFE_IMAGE_DATA_URL_RE", app_js)
        forbidden = re.compile(r'innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|new Function|\.href\s*=|setAttribute\(["\']href')
        self.assertIsNone(forbidden.search(app_js))


if __name__ == "__main__":
    unittest.main()
