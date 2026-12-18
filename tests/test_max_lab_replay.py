"""Offline checks of the lab record/replay tool. Run with python3 tests/test_max_lab_replay.py."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/max_lab"))
sys.path.insert(0, str(ROOT / "tests"))

from replay import RecordingClient, ReplayClient, ReplayMiss  # noqa: E402
from src.core import max_engine as engine  # noqa: E402
import test_max_v2_engine as base  # noqa: E402


class ReplayTests(unittest.TestCase):
    replies = {"v6_math_deep": "I get eleven.\nFINAL_ANSWER: 11", "v5_math_fast_0": base.V4Tests.short_a,
               "v5_math_fast_1": base.V4Tests.short_b, "v6_math_reflect0_deep": "Rechecked: ten.\nFINAL_ANSWER: 10",
               "v6_math_certify0": "unknown"}

    def run_engine(self, client, prompt=base.V4Tests.short_prompt):
        with patch.object(engine, "run_python_sandboxed", side_effect=base.local_sandbox):
            return engine.Qwen4MaxEngine(client).solve(prompt, mode="max_v6", route_override="math_logic",
                                                       max_tokens_cap=16384, enforce_budget_on_max=True)

    def test_replay_reproduces_a_recorded_run_without_the_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rec.jsonl"
            recorder = RecordingClient(base.RaceMockClient(self.replies), path)
            recorder.problem = "p1"
            live = self.run_engine(recorder)
            replay = ReplayClient(path)
            replay.problem = "p1"
            again = self.run_engine(replay)
        self.assertEqual(live.content, "Rechecked: ten.\nFINAL_ANSWER: 10")
        self.assertEqual((again.content, again.early_exit_reason), (live.content, live.early_exit_reason))
        self.assertEqual([s["branch_id"] for s in again.stages], [s["branch_id"] for s in live.stages])

    def test_replay_refuses_changed_requests_and_cancelled_branches(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rec.jsonl"
            recorder = RecordingClient(base.RaceMockClient(dict(self.replies, v6_math_deep="FINAL_ANSWER: 10"),
                                                      order=("v6_math_deep", "v5_math_fast_0")), path)
            recorder.problem = "p1"
            first = self.run_engine(recorder)
            self.assertEqual(first.early_exit_reason, "v6_math_cross_checked")
            changed = ReplayClient(path)
            changed.problem = "p1"
            with self.assertRaises(ReplayMiss):
                self.run_engine(changed, prompt=base.V4Tests.short_prompt.replace("four", "five"))
            # The recorded run cancelled v5_math_fast_1; a replay that needs it must refuse.
            needy = ReplayClient(path)
            needy.problem = "p1"
            needy.records[("p1", "v6_math_deep")][0]["seq"] = 9
            with self.assertRaises(ReplayMiss):
                self.run_engine(needy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
