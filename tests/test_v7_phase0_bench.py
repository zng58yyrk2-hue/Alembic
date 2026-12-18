"""Offline checks of the Phase 0 bench: stream assembly, helpers, and a full dry run against the fake server,
so a real model load is never wasted on a crash in the bench itself."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import phase0_harness_bench as bench  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402


class HelperTests(unittest.TestCase):
    def test_assemble_joins_fragmented_tool_calls_and_text(self):
        events = [
            {"choices": [{"delta": {"reasoning_content": "thin"}}]},
            {"choices": [{"delta": {"reasoning_content": "king"}}]},
            {"choices": [{"delta": {"content": "Hi"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c0", "function": {"name": "calc",
                                                                                         "arguments": ""}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"a\":"}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 1, "id": "c1", "function": {"name": "x",
                                                                                         "arguments": "{}"}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": " 1}"}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 10}, "timings": {"cache_n": 4, "prompt_n": 6}},
        ]
        out = bench.assemble(events)
        self.assertEqual(out["reasoning"], "thinking")
        self.assertEqual(out["content"], "Hi")
        self.assertEqual([(c["id"], c["name"], c["arguments"]) for c in out["tool_calls"]],
                         [("c0", "calc", "{\"a\": 1}"), ("c1", "x", "{}")])
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual((bench.prompt_tokens(out), bench.cached_tokens(out)), (10, 4))

    def test_safe_calc_only_does_arithmetic(self):
        self.assertEqual(bench.safe_calc("48271 * 9311"), 48271 * 9311)
        self.assertEqual(bench.safe_calc("10 // 3"), 3)
        for bad in ("__import__('os')", "2 ** 999999", "a + 1", 5, "x" * 300):
            self.assertTrue(str(bench.safe_calc(bad)).startswith("error"), bad)

    def test_block_and_leak_detection(self):
        self.assertEqual(bench.first_js_block("x\n```javascript\nlet a=1;\n```\n"), "let a=1;\n")
        self.assertIsNone(bench.first_js_block("no code"))
        self.assertTrue(bench.leaked_tool_text({"content": "<tool_call>{}</tool_call>", "reasoning": ""}))
        self.assertFalse(bench.leaked_tool_text({"content": "plain", "reasoning": "thinking"}))


class DryRunTests(unittest.TestCase):
    def test_every_profile_a_probe_runs_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlamaServer(n_slots=5) as fake:
            out = Path(tmp) / "bench.json"
            res = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/phase0_harness_bench.py"),
                                  "--dry-run-url", fake.base_url, "--format-n", "2", "--out", str(out),
                                  "--probes", "props,template,prefill,decode,toolloop,format,survival,slotsave,image,longctx"],
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            probes = json.loads(out.read_text())["profiles"]["dry"]["probes"]
            for name, value in probes.items():
                self.assertNotIn("error", value, f"{name}: {value}")
            loop = probes["toolloop"]["echo_reasoning"]
            self.assertIn(str(loop["expected"]), loop["turns"][-1]["final"])
            self.assertGreater(loop["mean_cache_hit_after_first"], 0.5)
            for variant in ("json_args", "fenced_block"):
                self.assertEqual(probes["format"][variant]["delivered_ok"], 2, probes["format"][variant])
            self.assertTrue(probes["template"]["with_reasoning_high"]["has_reasoning_1"])
            self.assertFalse(probes["template"]["after_next_user_high"]["has_reasoning_1"])
            self.assertIn("pinned_main_plus_3", probes["survival"])
            self.assertTrue(probes["slotsave"]["save"]["ok"])
            self.assertEqual(probes["longctx"]["n_ctx_per_slot"], 16384)
            self.assertIn("skipped", probes["longctx"]["64000"])  # the fake slot is far too small
            self.assertTrue((Path(tmp) / "phase0_raw_raw" / "chat_template.jinja").exists()
                            or any(Path(tmp).glob("*_raw/chat_template.jinja")))


if __name__ == "__main__":
    unittest.main()
