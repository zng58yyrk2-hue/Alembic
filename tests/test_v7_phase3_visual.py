"""Phase 3-3: contact sheet, review sub-agent, order-swapped comparison, check_visual tool."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness import tools as T  # noqa: E402
from src.harness.visual import Capture, browser_capturer, check_visual_tool, compare_sheets, review_sheet  # noqa: E402
from src.harness.workspace import Workspace  # noqa: E402
from src.verifiers import browser_capture as bc  # noqa: E402
from src.verifiers import pixels as P  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402
from tests.test_v7_phase3_pixels import scene  # noqa: E402


class SheetTests(unittest.TestCase):
    def test_contact_sheet_lays_out_shrunk_frames(self):
        frames = [scene(20), scene(60), scene(100), scene(140)]
        sheet = P.decode_png(P.contact_sheet(frames, columns=2, shrink=2, gap=8))
        self.assertEqual((sheet.width, sheet.height), (2 * 100 + 3 * 8, 2 * 75 + 3 * 8))
        self.assertEqual(sheet.pixel(0, 0), (128, 128, 128), "grey gap")
        self.assertEqual(sheet.pixel(8 + 15, 8 + 30), (220, 30, 30), "frame 1 square at (20..60)/2")
        self.assertEqual(sheet.pixel(8 + 100 + 8 + 35, 8 + 30), (220, 30, 30), "frame 2 square moved right")
        self.assertEqual(sheet.pixel(8 + 100 + 8 + 5, 8 + 30), (255, 255, 255))
        round_trip = P.decode_png(P.encode_png(sheet))
        self.assertEqual(round_trip.rows, sheet.rows)


def vision_fake(answers):
    """Replies in sequence; records what each request contained."""
    seen = []

    def respond(body):
        seen.append(body)
        return {"content": answers[min(len(seen) - 1, len(answers) - 1)]}
    return respond, seen


class ReviewTests(unittest.TestCase):
    def test_review_returns_structured_defects(self):
        respond, seen = vision_fake(['Here: {"defects": ["wheel is oval"], "missing": ["sail"], "motion_ok": true,'
                                     ' "score": 3}'])
        with FakeLlamaServer(respond=respond) as fake:
            llm = DeepConfClient(fake.base_url, {}, vision_enabled=True)
            verdict = review_sheet(llm, "a pelican riding a bicycle with a sail", P.contact_sheet([scene(20)]))
        self.assertEqual(verdict, {"ok": True, "defects": ["wheel is oval"], "missing": ["sail"], "motion_ok": True,
                                   "score": 3})
        parts = seen[0]["messages"][1]["content"]
        self.assertEqual([p["type"] for p in parts], ["text", "image_url"])
        self.assertEqual(seen[0]["chat_template_kwargs"], {"reasoning_effort": "low"})

    def test_unreadable_review_is_reported_not_guessed(self):
        respond, _ = vision_fake(["looks great!"])
        with FakeLlamaServer(respond=respond) as fake:
            verdict = review_sheet(DeepConfClient(fake.base_url, {}, vision_enabled=True), "x", P.contact_sheet([scene(1)]))
        self.assertFalse(verdict["ok"])

    def test_comparison_needs_both_orders_to_agree(self):
        a, b = P.contact_sheet([scene(20)]), P.contact_sheet([scene(60)])
        for answers, winner in ((["1", "2"], "A"), (["2", "1"], "B"), (["1", "1"], None), (["TIE", "TIE"], None)):
            respond, seen = vision_fake(answers)
            with FakeLlamaServer(respond=respond) as fake:
                result = compare_sheets(DeepConfClient(fake.base_url, {}, vision_enabled=True), "x", a, b)
            self.assertEqual(result["winner"], winner, answers)
            first_image = [p for p in seen[0]["messages"][1]["content"] if p["type"] == "image_url"][0]
            second_call_first = [p for p in seen[1]["messages"][1]["content"] if p["type"] == "image_url"][0]
            self.assertNotEqual(first_image, second_call_first, "second ask shows the candidates swapped")


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Workspace(Path(self.tmp.name) / "files")
        self.ws.write_text("index.html", "<html><body><canvas></canvas></body></html>")
        self.ctx = T.ToolContext(self.ws)

    def tearDown(self):
        self.tmp.cleanup()

    def run_tool(self, capturer, llm=None, animated=True):
        tool = check_visual_tool(capturer, llm)
        return tool["handler"]({"path": "index.html", "request": "a moving red square", "animated": animated}, self.ctx)

    def test_without_a_capturer_it_says_so(self):
        res = self.run_tool(None)
        self.assertFalse(res.ok)
        self.assertIn("[UNAVAILABLE]", res.text)

    def test_capture_times_are_validated_sorted_deduplicated_and_reported(self):
        capturer = mock.Mock(return_value=Capture([scene(20), scene(60), scene(100)], []))
        tool = check_visual_tool(capturer)
        args = {"path": "index.html", "request": "moving square", "animated": True}
        for times in ([1.0, 4.0, 9.0], [9, 4, 1, 9]):
            result = tool["handler"]({**args, "times": times}, self.ctx)
            self.assertTrue(result.ok, result.text)
            capturer.assert_called_with(self.ws.read_text("index.html"), [1.0, 4.0, 9.0])
            self.assertEqual(result.text.splitlines()[0], "Frames at 1.0, 4.0, 9.0 s.")
        capturer.reset_mock()
        for times in ([], [1] * 7, [0.09], [31], [True], True, ["1"], None, [float("nan")], [float("inf")]):
            with self.subTest(times=times):
                result = tool["handler"]({**args, "times": times}, self.ctx)
                self.assertFalse(result.ok)
                self.assertTrue(result.text.startswith("[REFUSED]"))
        capturer.assert_not_called()

    def test_browser_capture_timeout_covers_the_last_frame(self):
        result = bc.CaptureResult(ok=True, frames=[
            bc.CapturedFrame(at, scene(x), "") for at, x in ((1000, 20), (10000, 60), (25000, 100))])
        with mock.patch.object(bc, "capture_html", return_value=result) as capture_html:
            capture = browser_capturer()("<canvas></canvas>", [1.0, 10.0, 25.0])
        capture_html.assert_called_once_with("<canvas></canvas>", width=960, height=720,
                                             frame_times_ms=(1000, 10000, 25000), clock="real", timeout_s=40)
        self.assertEqual(capture.times, [1.0, 10.0, 25.0])

    def test_frozen_page_fails_on_pixel_facts_alone(self):
        res = self.run_tool(lambda html, times: Capture([scene(20)] * 4, []))
        self.assertFalse(res.ok)
        self.assertIn("nothing visibly moves", res.text)
        self.assertIn("only pixel facts", res.text)

    def test_moving_page_with_reviewer_and_page_errors(self):
        frames = [scene(x) for x in (20, 50, 80, 110)]
        respond, seen = vision_fake(['{"defects": [], "missing": [], "motion_ok": true, "score": 5}'])
        with FakeLlamaServer(respond=respond) as fake:
            llm = DeepConfClient(fake.base_url, {}, vision_enabled=True)
            good = self.run_tool(lambda html, times: Capture(frames, []), llm)
            self.assertTrue(good.ok, good.text)
            self.assertIn("Reviewer score 5/5", good.text)
            self.assertNotIn("base64", good.text, "the coordinator reads text, never the image")
            self.assertEqual(len(seen[0]["messages"]), 2, "the reviewer starts from a fresh, small context")
            broken = self.run_tool(lambda html, times: Capture(frames, ["TypeError: x is undefined"]), llm)
            self.assertFalse(broken.ok)
            self.assertIn("Page errors: TypeError", broken.text)
        refused = self.run_tool(lambda html, times: None)
        self.assertIn("safety self-check failed", refused.text)



class RealCaptureTests(unittest.TestCase):
    def test_overnight_pages_through_check_visual(self):
        from src.harness.visual import browser_capturer
        from src.verifiers import browser_capture as bc
        ok, why = bc.capture_status()
        if not ok:
            self.skipTest(f"capture unavailable here: {why}")
        fixtures = ROOT / "tests/fixtures/overnight_pages"
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp) / "files")
            tool = check_visual_tool(browser_capturer())
            for path, expected in (("u02_four_seasons/seasons.html", False), ("p01_pelican/pelican_eras.html", True)):
                with self.subTest(page=path):
                    name = Path(path).name
                    shutil.copyfile(fixtures / path, ws.root / name)
                    result = tool["handler"]({"path": name, "request": "visible animated scenes", "animated": True},
                                             T.ToolContext(ws))
                    self.assertEqual(result.ok, expected, result.text)
                    if not expected:
                        self.assertIn("main picture", result.text)
                        self.assertFalse(result.data["evidence"][0]["ok"])

    def test_check_visual_with_the_real_sandboxed_browser(self):
        from src.harness.visual import browser_capturer
        from src.verifiers import browser_capture as bc
        ok, why = bc.capture_status()
        if not ok:
            self.skipTest(f"capture unavailable here: {why}")
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp) / "files")
            ws.write_text("moving.html", "<html><body style='margin:0;background:#fff'><div id='b' style='position:absolute;"
                          "top:220px;width:160px;height:160px;background:red;animation:m 5s linear forwards'></div><style>"
                          "@keyframes m{from{left:100px}to{left:650px}}</style></body></html>")
            ws.write_text("blank.html", "<html><body style='background:#fff'></body></html>")
            tool = check_visual_tool(browser_capturer(), None)
            moving = tool["handler"]({"path": "moving.html", "request": "a red square moving right", "animated": True},
                                     T.ToolContext(ws))
            self.assertTrue(moving.ok, moving.text)
            blank = tool["handler"]({"path": "blank.html", "request": "a red square", "animated": True}, T.ToolContext(ws))
            self.assertFalse(blank.ok)
            self.assertIn("blank", blank.text)

    def test_three_scene_is_drawn_in_software(self):
        # 12-12: the capture browser draws WebGL with SwiftShader; before, 3D pages were only "unavailable".
        from src.harness.visual import browser_capturer
        from src.verifiers import browser_capture as bc
        ok, why = bc.capture_status()
        if not ok:
            self.skipTest(f"capture unavailable here: {why}")
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp) / "files")
            ws.write_text("three.html", "<!DOCTYPE html><html><body style='margin:0'><canvas id='c' width='640' "
                          "height='480'></canvas><script src='vendor/three.js'></script><script>"
                          "const r=new THREE.WebGLRenderer({canvas:document.getElementById('c')});"
                          "const s=new THREE.Scene();s.background=new THREE.Color(0x87ceeb);"
                          "const cam=new THREE.PerspectiveCamera(50,4/3,0.1,100);cam.position.z=4;"
                          "s.add(new THREE.AmbientLight(0xffffff,0.6));const d=new THREE.DirectionalLight(0xffffff,2);"
                          "d.position.set(2,3,4);s.add(d);const m=new THREE.Mesh(new THREE.TorusKnotGeometry(0.8,0.3,96,12),"
                          "new THREE.MeshStandardMaterial({color:0xff7a59}));s.add(m);"
                          "function loop(t){m.rotation.y=t/400;r.render(s,cam);requestAnimationFrame(loop);}"
                          "requestAnimationFrame(loop);</script></body></html>")
            tool = check_visual_tool(browser_capturer(), None)
            result = tool["handler"]({"path": "three.html", "request": "a rotating orange knot", "animated": True},
                                     T.ToolContext(ws))
            self.assertNotIn("UNAVAILABLE", result.text)
            self.assertTrue(result.ok, result.text)
            self.assertFalse(result.data["pixels"]["blank"])
            self.assertFalse(result.data["pixels"]["static"])


if __name__ == "__main__":
    unittest.main()
