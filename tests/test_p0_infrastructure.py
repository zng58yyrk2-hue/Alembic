"""Offline regressions for request deadlines, memory recovery, and webpage/vision tools."""
import base64
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import zlib
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backend import server_manager, watchdog
from src.core import deepconf, max_engine
from src.verifiers import browser_capture, sandbox, svg_runtime


def png(width=1, height=1):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = (b"\0" + b"\xff\0\0" * width) * height
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels))
            + chunk(b"IEND", b""))


IMAGE = {"type": "image_url", "image_url": {
    "url": "data:image/png;base64," + base64.b64encode(png()).decode("ascii"),
}}


def events(text):
    return [dict(choices=[dict(delta=dict(content=text), finish_reason="stop")]),
            dict(usage=dict(completion_tokens=1))]


class FakeTransport(deepconf.DeepConfClient):
    def __init__(self, *, vision=False):
        super().__init__("http://offline.invalid", {}, vision_enabled=vision)
        self.calls = []
        self.clock = 100.0
        self.respond = lambda path, payload: events("done")

    def monotonic(self):
        return self.clock

    @contextmanager
    def _response(self, path, payload, check, interval, deadline):
        check()
        self.calls.append((path, payload, deadline))

        def stream():
            for entry in self.respond(path, payload):
                yield b"data: " + json.dumps(entry).encode()
            yield b"data: [DONE]"

        yield stream()


class DeadlineTests(unittest.TestCase):
    def test_native_keeps_working_after_600_and_hard_deadline_stops_delivery(self):
        for now, timed_out in [(701, False), (1000, True)]:
            with self.subTest(now=now):
                client = FakeTransport()

                def respond(path, payload):
                    client.clock = now
                    return events("done")

                client.respond = respond
                with patch.object(deepconf.time, "monotonic", client.monotonic):
                    result = max_engine.Qwen4MaxEngine(client).solve("hello", mode="native_xhigh", deadline_s=900)
                self.assertEqual(client.calls[0][2], 1000)
                self.assertEqual((result.content, result.timed_out), ("" if timed_out else "done", timed_out))
                self.assertFalse(result.infra_failed)

    def test_ultra_parallel_uses_the_question_deadline(self):
        client = FakeTransport()

        def respond(path, payload):
            client.clock = max(client.clock, 750)
            return events("<html><svg></svg></html>")

        client.respond = respond
        verdict = dict(passed=True, score=1.0)
        with patch.object(deepconf.time, "monotonic", client.monotonic), \
             patch.object(max_engine._SolveRun, "svg", return_value=verdict):
            result = max_engine.Qwen4MaxEngine(client).solve(
                "Build an HTML <svg> scene.", mode="max_v6", deadline_s=2000,
                max_tokens_cap=65536, max_workers_cap=1, enforce_budget_on_max=True)
        self.assertEqual(result.diagnostics["v6_tier"], "ultra")
        self.assertIn("<svg>", result.content)
        self.assertEqual([call[2] for call in client.calls], [2100, 2100])
        self.assertEqual(result.diagnostics["charged_completion_tokens"], 2)

    def test_explicit_short_timeout_and_external_cancel_still_bind(self):
        for cancelled in (False, True):
            client = FakeTransport()
            cancel = threading.Event()

            def respond(path, payload):
                if cancelled:
                    cancel.set()
                else:
                    client.clock = 120
                return events("late")

            client.respond = respond
            with patch.object(deepconf.time, "monotonic", client.monotonic):
                result = client.generate_trajectory([], deadline_monotonic=1000, timeout=20, cancel_event=cancel,
                                                    max_tokens=17)
            self.assertEqual(client.calls[0][2], 120)
            self.assertEqual(result.abort_reason, "sibling_early_exit" if cancelled else "deadline_exceeded")
            self.assertEqual(result.budget_charge_tokens, 17)

    def test_standalone_requests_have_a_hard_limit_past_600_seconds(self):
        for now, aborted in [(701, False), (3700, True)]:
            client = FakeTransport()

            def respond(path, payload):
                client.clock = now
                return events("done")

            client.respond = respond
            with patch.object(deepconf.time, "monotonic", client.monotonic):
                result = client.generate_trajectory([])
            self.assertEqual(client.calls[0][2], 3700)
            self.assertEqual(result.aborted, aborted)

    def test_v4_soft_cutoff_stops_at_absolute_margin_and_preserves_shorter_timeout(self):
        client = FakeTransport()
        result = max_engine.MaxRunResult("max_v4", "math_logic", "", 0, 0, 0, 0, 0)
        result.diagnostics["_best_fallback_content"] = "held"
        run = max_engine._V4Run(client, result, 1200, None, None)
        for timeout, now, expected_exception, reason in [
            (None, 1190, max_engine._V4OutOfTime, 1190),
            (20, 120, max_engine._RunStopped, 120),
        ]:
            with self.subTest(timeout=timeout):
                client.clock = 100

                def respond(path, payload):
                    client.clock = now
                    return events("late")

                client.respond = respond
                with patch.object(deepconf.time, "monotonic", client.monotonic), self.assertRaises(expected_exception):
                    run.one([], branch_id="v4_test", timeout=timeout)
                self.assertEqual(client.calls[-1][2], reason)


class WatchdogTests(unittest.TestCase):
    @staticmethod
    def snapshot(wall, swap, *, monotonic=None, free=30, swapouts=0):
        return watchdog.MemorySnapshot(wall, free, swap, 4096, None, "", "", page_size=16384,
                                       swapout_pages=swapouts, sampled_monotonic=wall if monotonic is None else monotonic)

    def test_wake_accepts_stable_swap_only_after_fresh_sample(self):
        initial = self.snapshot(100, 100)
        wake = self.snapshot(3700, 3300, monotonic=103, swapouts=200000)
        stable = self.snapshot(3703, 3290, monotonic=106, swapouts=200000)
        with patch.object(watchdog, "capture_memory_snapshot", side_effect=[initial, wake, stable]):
            guard = watchdog.SafetyWatchdog()
            self.assertIs(guard.check(), wake)
            self.assertIs(guard.baseline, initial)
            self.assertIs(guard.check(), stable)
            self.assertIs(guard.baseline, stable)

    def test_low_memory_absolute_swap_and_active_spike_abort_immediately(self):
        cases = [
            (self.snapshot(3700, 3300, free=4), "free_pct"),
            (self.snapshot(3700, 4100), "exceeded guardrails"),
            (self.snapshot(103, 3300), "exceeded guardrails"),
            (self.snapshot(3700, 3300, free=10), "exceeded guardrails"),
        ]
        for sample, message in cases:
            with self.subTest(sample=sample), patch.object(
                    watchdog, "capture_memory_snapshot", side_effect=[self.snapshot(100, 100), sample]):
                guard = watchdog.SafetyWatchdog()
                with self.assertRaisesRegex(RuntimeError, f"SAFETY ABORT:.*{message}"):
                    guard.check()

    def test_post_wake_paging_aborts_at_the_first_fresh_poll(self):
        wake = self.snapshot(3700, 3300, swapouts=200000)
        paging = self.snapshot(3703, 3310, swapouts=200640)
        with patch.object(watchdog, "capture_memory_snapshot",
                          side_effect=[self.snapshot(100, 100), wake, paging]):
            guard = watchdog.SafetyWatchdog()
            guard.check()
            with self.assertRaisesRegex(RuntimeError, "SAFETY ABORT"):
                guard.check()

    def test_sustained_fast_swap_growth_aborts_before_capacity_limits(self):
        fast = self.snapshot(103, 180, swapouts=5000)
        sustained = self.snapshot(106, 260, swapouts=10000)
        with patch.object(watchdog, "capture_memory_snapshot",
                          side_effect=[self.snapshot(100, 100), fast, sustained]):
            guard = watchdog.SafetyWatchdog()
            guard.check()
            with self.assertRaisesRegex(RuntimeError, "sustained swap growth"):
                guard.check()


    def test_load_burst_inside_settle_window_is_tolerated_but_later_thrashing_is_not(self):
        burst1 = self.snapshot(103, 180, swapouts=5000)
        burst2 = self.snapshot(106, 560, swapouts=30000)
        calm = self.snapshot(147, 560, swapouts=30000)
        late1 = self.snapshot(150, 640, swapouts=35000)
        late2 = self.snapshot(153, 720, swapouts=40000)
        with patch.object(watchdog, "capture_memory_snapshot",
                          side_effect=[self.snapshot(100, 100), burst1, burst2, calm, late1, late2]):
            guard = watchdog.SafetyWatchdog(settle_s=45.0)
            guard.check(); guard.check(); guard.check(); guard.check()
            with self.assertRaisesRegex(RuntimeError, "sustained swap growth"):
                guard.check()

    def test_settle_window_keeps_the_free_memory_floor(self):
        low = self.snapshot(103, 100, free=4)
        with patch.object(watchdog, "capture_memory_snapshot", side_effect=[self.snapshot(100, 100), low]):
            guard = watchdog.SafetyWatchdog(settle_s=45.0)
            with self.assertRaisesRegex(RuntimeError, "SAFETY ABORT: memory_pressure"):
                guard.check()

class SharedMemoryRuleTests(unittest.TestCase):
    """Rules audit 2026-12-12: low free % alone is normal on macOS; stop on swapping or a hard floor."""

    @staticmethod
    def snapshot(wall, *, free, swapouts=0, swap=100):
        return watchdog.MemorySnapshot(wall, free, swap, 4096, None, "", "", page_size=16384,
                                       swapout_pages=swapouts, sampled_monotonic=wall)

    def test_verdict(self):
        stop = watchdog.memory_stop_reason
        self.assertIsNone(stop(9, swapping=False))
        self.assertIsNone(stop(7, swapping=False))            # the 12-10 arena stopped runs like this with 0 swap
        self.assertIsNone(stop(30, swapping=False, pressure_level=2))   # "warn" is routine under load
        self.assertIn("while swapping", stop(7, swapping=True))
        self.assertIn("hard floor", stop(5, swapping=False))
        self.assertIn("critical", stop(30, swapping=False, pressure_level=4))

    def test_standard_guard_runs_on_at_seven_percent_without_swapping_and_stops_when_it_swaps(self):
        start, calm, paging = self.snapshot(100, free=20), self.snapshot(103, free=7), self.snapshot(106, free=7, swapouts=64)
        with patch.object(watchdog, "capture_memory_snapshot", side_effect=[start, calm, paging]):
            guard = watchdog.standard_watchdog(settle_s=0)
            self.assertIs(guard.check(), calm)
            with self.assertRaisesRegex(RuntimeError, "SAFETY ABORT: memory_pressure .*while swapping"):
                guard.check()

    def test_standard_guard_hard_floor(self):
        with patch.object(watchdog, "capture_memory_snapshot",
                          side_effect=[self.snapshot(100, free=20), self.snapshot(103, free=5)]):
            with self.assertRaisesRegex(RuntimeError, "hard floor"):
                watchdog.standard_watchdog(settle_s=0).check()

    def test_other_apps_memory_groups_helpers_and_skips_the_model(self):
        ps = ("  204800 /Applications/Claude.app/Contents/MacOS/Claude\n"
              "  307200 /Applications/Claude.app/Contents/Frameworks/Claude Helper (Renderer)\n"
              " 9000000 /Users/x/llama-server\n  102400 /Applications/Codex.app/Contents/MacOS/Codex (Aperitif)\n")
        with patch.object(watchdog.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, ps, "")):
            apps = watchdog.other_apps_memory()
        self.assertEqual(apps[0], {"app": "Claude", "rss_gib": 0.49})
        self.assertNotIn("llama-server", [a["app"] for a in apps])

    def test_standard_guard_tolerates_the_load_burst_below_eight_percent_but_not_the_hard_floor(self):
        start = self.snapshot(100, free=20)
        burst = self.snapshot(103, free=7, swapouts=64)
        later = self.snapshot(150, free=7, swapouts=128)
        with patch.object(watchdog, "capture_memory_snapshot", side_effect=[start, burst, later]):
            guard = watchdog.standard_watchdog()
            self.assertIs(guard.check(), burst)
            with self.assertRaisesRegex(RuntimeError, "while swapping"):
                guard.check()
        with patch.object(watchdog, "capture_memory_snapshot",
                          side_effect=[start, self.snapshot(103, free=5, swapouts=64)]):
            with self.assertRaisesRegex(RuntimeError, "hard floor"):
                watchdog.standard_watchdog().check()


class WebRuntimeTests(unittest.TestCase):
    def test_apple_silicon_node_profile_and_intel_fallback(self):
        target = "/opt/homebrew/Cellar/node/25.0.1/bin/node"
        with patch.object(sandbox.os.path, "isfile", return_value=True), \
             patch.object(sandbox.os, "access", return_value=True), \
             patch.object(sandbox.os.path, "realpath", return_value=target):
            self.assertEqual(sandbox.find_node_executable(), target)
        with patch.object(sandbox.os.path, "isfile", side_effect=lambda p: p == "/usr/local/bin/node"), \
             patch.object(sandbox.os, "access", return_value=True), \
             patch.object(sandbox.os.path, "realpath", side_effect=lambda p: p):
            self.assertEqual(sandbox.find_node_executable(), "/usr/local/bin/node")
        cmd = sandbox.node_sandbox_command("/private/tmp/control", target)
        self.assertEqual(cmd[3], target)
        self.assertIn(f'(literal "{target}")', cmd[2])
        self.assertIn("(deny network*)", cmd[2])
        self.assertNotIn("/opt/homebrew", cmd[2].split("(allow file-write*")[1])

    @staticmethod
    def validate(html, **options):
        return svg_runtime.validate_html_svg(html, required_ids=[], required_substrings=[],
                                             forbidden_substrings=[], **options)

    def test_canvas_audio_scoped_selectors_and_pause_with_unrelated_button_id(self):
        html = """<html><body>
        <canvas class="stage" data-mode="draw outside"></canvas>
        <section class="studio"><canvas class="stage" data-mode="draw main"></canvas>
        <button id="transport" aria-label="Pause animation"><span>Pause</span></button></section>
        <script>
        const area = document.querySelector('.studio');
        const canvas = area.querySelector('canvas.stage[data-mode~="main"]');
        if (area.querySelectorAll('canvas.stage, [aria-label]').length !== 2) throw Error("scope");
        if (document.querySelector('section.studio > canvas[data-mode^="draw "]') !== canvas) throw Error("tree");
        const ctx = canvas.getContext('2d');
        if (ctx !== canvas.getContext('2d')) throw Error("cache");
        const audio = new (window.AudioContext || window.webkitAudioContext)();
        const osc = audio.createOscillator();
        osc.connect(audio.createGain()).connect(audio.destination);
        osc.frequency.setValueAtTime(300, audio.currentTime).linearRampToValueAtTime(600, 1);
        osc.start(); osc.stop(1);
        let paused = false;
        area.querySelector('[aria-label]').addEventListener('click', () => paused = !paused);
        function animate(t) {
          if (!paused) { ctx.clearRect(0, 0, 50, 50); ctx.fillRect(t, 5, 12, 12); }
          requestAnimationFrame(animate);
        }
        requestAnimationFrame(animate);
        </script></body></html>"""
        verdict = self.validate(html, require_svg=False)
        self.assertTrue(verdict["passed"], verdict)
        sim = verdict["details"]["runtime_sim"]
        self.assertEqual(sim["paused_mutations_10f"], 0)
        self.assertEqual(sim["resumed_mutations_10f"], 10)
        self.assertGreater(sim["canvas_frame_changes"], 1)
        flat = self.validate(html.replace("fillRect(t,", "fillRect(2,"), require_svg=False)
        self.assertFalse(flat["checks"]["js_dynamic_motion"])
        self.assertTrue(flat["checks"]["canvas_draws"])
        broken = self.validate(html.replace("() => paused = !paused", "() => {}"), require_svg=False)
        self.assertFalse(broken["checks"]["js_pause_works"])
        self.assertFalse(self.validate(html)["checks"]["svg_xml_valid"])

    def test_pure_css_motion_requires_referenced_keyframes(self):
        page = "<html><style>@keyframes move { to { opacity: 0 } } .dot { animation: move 1s }</style></html>"
        self.assertTrue(self.validate(page, require_svg=False)["passed"])
        self.assertFalse(self.validate(page.replace("animation: move", "animation: other"), require_svg=False)["passed"])


class RoutingTests(unittest.TestCase):
    def test_routes_for_web_languages_and_unmarked_proofs(self):
        prompts = {
            "html_web": ["Build a Canvas 2D animation.", "Create a WebGL2 scene in HTML.",
                         "制作一个纯 CSS 网页。"],
            "coding_general": ["Write a JavaScript function.", "实现一个TypeScript解析器。", "用C++编写这个程序。",
                               "Write a Rust program.", "Implement it in Go.", "Write a SQL query."],
            "math_proof": ["Prove that there are infinitely many prime numbers.", "求证下列不等式。"],
            "html_svg": ["Build an HTML page with an inline <svg> animation."],
            "coding": ["Implement the specified Python functions."],
            "math_logic": ["Return FINAL_ANSWER: followed by the value."],
            "open_long": ["Build a roadmap for integrating the feedback, including budget and staffing.",
                          "Design a staffing plan for the migration to Rust."],
        }
        for expected, prompts_for_route in prompts.items():
            for prompt in prompts_for_route:
                self.assertEqual(max_engine.route_task(prompt), expected, prompt)

    def test_nonpython_and_proofs_use_their_own_instructions_and_budget(self):
        for prompt in ["Write the sorting function in Go.", "Prove every even integer is divisible by two."]:
            client = FakeTransport()
            r = max_engine.Qwen4MaxEngine(client).solve(prompt, mode="max_v6", max_tokens_cap=123,
                                                        enforce_budget_on_max=True)
            self.assertEqual(r.content, "done")
            payload = client.calls[0][1]
            self.assertEqual(payload["max_tokens"], 123)
            self.assertEqual(payload["messages"][-1]["content"], prompt)
            self.assertNotIn("BUDGET:", str(payload))
            self.assertEqual(r.diagnostics["charged_completion_tokens"], 1)

    def test_webgl_uses_web_pipeline_without_requiring_svg(self):
        client = FakeTransport()
        html = """<html><canvas id="scene"></canvas><script>
        const gl = document.getElementById('scene').getContext('webgl2');
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        </script></html>"""
        client.respond = lambda path, payload: events(html)
        solver = max_engine.Qwen4MaxEngine(client)
        result = solver.solve("Create a self-contained WebGL2 page.", mode="max_v6", deadline_s=10)
        self.assertEqual(result.route, "html_web")
        self.assertEqual(result.content, f"```html\n{html}\n```")
        self.assertEqual(result.tool_calls, 2)
        self.assertEqual(len(client.calls), 2)


class VisionTests(unittest.TestCase):
    def test_server_enables_projector_only_by_request_without_starting(self):
        with patch.object(server_manager, "_pick_free_port", return_value=15123):
            plain = server_manager.IsolatedLlamaServer(watchdog=object()).build_cmd()
            enabled = server_manager.IsolatedLlamaServer(watchdog=object(), vision_enabled=True).build_cmd()
        self.assertIn("--no-mmproj", plain)
        self.assertNotIn("--mmproj", plain)
        self.assertNotIn("--no-mmproj", enabled)
        self.assertEqual(Path(enabled[enabled.index("--mmproj") + 1]), server_manager.MMPROJ_PATH)
        self.assertIn(server_manager.MMPROJ_PATH.name, ("mmproj-F16.gguf", "mmproj-F32.gguf"))

    def test_native_mixed_input_is_preserved_and_remote_images_are_rejected(self):
        parts = [IMAGE, {"type": "text", "text": "What is pictured?"}]
        client = FakeTransport(vision=True)
        solver = max_engine.Qwen4MaxEngine(client)
        self.assertEqual(solver.solve(parts, mode="native_high").content, "done")
        self.assertEqual(client.calls[0][1]["messages"], [{"role": "user", "content": parts}])
        solver.solve("Plain text", mode="native_high")
        self.assertEqual(client.calls[1][1]["messages"][0]["content"], "Plain text")
        disabled = max_engine.Qwen4MaxEngine(FakeTransport())
        with self.assertRaisesRegex(ValueError, "vision-enabled"):
            disabled.solve(parts, mode="native_xhigh")
        with self.assertRaisesRegex(ValueError, "inline"):
            solver.solve([{"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}}])
        with self.assertRaisesRegex(ValueError, "reasoning_effort"):
            client.generate_trajectory([], reasoning_effort="unsupported")
        self.assertEqual(len(client.calls), 2)

    def test_image_continuation_preserves_images_and_charges_both_calls(self):
        client = FakeTransport(vision=True)
        parts = [{"type": "text", "text": "Describe the image."}, IMAGE]

        def respond(path, payload):
            if len(client.calls) == 1:
                return [{"choices": [{"delta": {"reasoning_content": "thinking"}}]}]
            return events("red")

        client.respond = respond
        tr = client.generate_trajectory([{"role": "user", "content": parts}], reasoning_cap=1, max_tokens=20)
        self.assertEqual((tr.content, tr.finish_reason), ("red", "forced_close_stop"))
        self.assertEqual([call[0] for call in client.calls], ["/v1/chat/completions"] * 2)
        self.assertEqual(client.calls[1][1]["messages"][0]["content"][:2], parts)
        self.assertEqual([call[1]["max_tokens"] for call in client.calls], [10, 10])
        self.assertEqual(tr.budget_charge_tokens, 11)

    def test_vision_judge_only_breaks_a_pass_tie_and_falls_back(self):
        verdict = dict(passed=True, score=1.0)
        candidates = [(verdict, 0.9, "<html>higher confidence</html>"),
                      (verdict, 0.2, "<html>better image</html>")]

        def capture(html, path, **kwargs):
            path.write_bytes(png())
            return str(path)

        for enabled, viable in [(False, True), (True, False), (True, True)]:
            client = FakeTransport(vision=enabled)
            client.respond = lambda path, payload: events("B")
            result = max_engine.MaxRunResult("max_v6", "html_svg", "", 0, 0, 0, 0, 0)
            run = max_engine._SolveRun(client, result, None, None, None)
            run.tokens_left = 40
            with patch.object(max_engine, "render_html_screenshot", side_effect=capture if viable else None) as capture_mock:
                if not viable:
                    capture_mock.return_value = None
                winner = run._choose_web_candidate("Draw a scene", candidates, 41)
                self.assertEqual(capture_mock.call_count, (2 if viable else 1) if enabled else 0)
            self.assertEqual(winner, candidates[int(enabled and viable)])
            self.assertEqual(run.tokens_left, 39 if enabled and viable else 40)
        with patch.object(max_engine, "render_html_screenshot") as capture_mock:
            failed = dict(passed=False, score=1.0)
            self.assertEqual(run._choose_web_candidate("Draw a scene", [candidates[0], (failed, .2, "fail")], 41),
                             candidates[0])
            capture_mock.assert_not_called()

    def test_screenshot_delegates_to_secure_capture_and_keeps_kernel_restrictions(self):
        # V7 Phase 3-1: Chrome needs child processes and two Mach services, so the old fork/Mach-free
        # profile could never render. The browser profile now allows forks and an allow-list, and keeps
        # networking, /Users and every block-listed service denied (see tests/test_v7_phase3_capture.py).
        calls = []

        def capture(html, **kwargs):
            calls.append(kwargs)
            frame = browser_capture.CapturedFrame(1000, png(), "x")
            return browser_capture.CaptureResult(ok=True, frames=[frame])

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "result.png"
            with patch.object(svg_runtime.browser_capture, "capture_html", side_effect=capture):
                self.assertEqual(svg_runtime.render_html_screenshot("<html></html>", output, 1, 1), str(output))
            self.assertEqual(output.read_bytes(), png())
            self.assertEqual((calls[0]["width"], calls[0]["height"], calls[0]["frame_times_ms"]), (1, 1, (1000,)))
            self.assertLessEqual(calls[0]["timeout_s"], 10)
            failed = browser_capture.CaptureResult(ok=False, reason="capture disabled: no supported Google Chrome",
                                                   errors=["page-controlled text"])
            with patch.object(svg_runtime.browser_capture, "capture_html", return_value=failed), \
                 self.assertLogs(svg_runtime.__name__, level="WARNING") as logs:
                self.assertIsNone(svg_runtime.render_html_screenshot("<html></html>", output))
            self.assertIn("no supported Google Chrome", logs.output[0])
            self.assertNotIn("page-controlled", "".join(logs.output))
        chrome = browser_capture.ChromeInstall(
            Path("/Applications/Google Chrome.app"), Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path("/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Versions/1"),
            (Path("/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Versions/1"
                  "/Helpers/Google Chrome Helper.app/Contents/MacOS/Google Chrome Helper"),))
        profile = browser_capture.build_browser_profile("/private/tmp/qwen4_capture_probe", chrome)
        self.assertIn("(deny network*)", profile)
        self.assertIn("(deny mach-lookup)", profile)
        self.assertIn('(deny file-read* file-write* (subpath "/Users"))', profile)
        self.assertNotIn("network-outbound", profile)
        self.assertIn("--no-sandbox", browser_capture._chrome_flags("/private/tmp/x", 1, 1, 9))

    def test_real_screenshot_seatbelt_denies_loopback(self):
        with tempfile.TemporaryDirectory(prefix="qwen4_render_probe_", dir="/tmp") as tmp:
            root = os.path.realpath(tmp)
            profile = sandbox.build_deny_default_profile(
                root, browser_executable="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
            result = sandbox._run_bounded_popen(
                ["/usr/bin/sandbox-exec", "-p", profile, "/bin/zsh", "-f", "-c",
                 "zmodload zsh/net/tcp && ztcp 127.0.0.1 9"],
                cwd=root, env={"PATH": "/usr/bin:/bin", "HOME": root, "TMPDIR": root},
                stdin_data=None, timeout_s=3, max_output_bytes=1024,
            )
            self.assertFalse(result.ok)
            self.assertIn("connection failed: operation not permitted", result.stderr.lower())

    def test_sandbox_artifact_reader_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            harmless = Path(tmp) / "sentinel.txt"
            harmless.write_text("synthetic sentinel")
            link = Path(tmp) / "artifact.png"
            link.symlink_to(harmless)
            with self.assertRaises(OSError):
                svg_runtime._read_bounded_artifact(link, 16 * 1024)


if __name__ == "__main__":
    unittest.main()
