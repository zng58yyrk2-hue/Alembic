from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.harness.reread_stats import reread_waste


def turn(seq, turn_number, prompt, generated, cached, *, role="solo"):
    return {"type": "model_turn", "seq": seq, "role": role, "turn": turn_number,
            "prompt_tokens": prompt, "generated_tokens": generated, "cached_tokens": cached}


class RereadWasteTests(unittest.TestCase):
    def test_only_counts_uncached_history_and_uses_receiving_turn(self):
        first = turn(1, 1, 1000, 500, None)
        second = turn(4, 2, 1800, 100, 1000)
        third = turn(7, 3, 2200, 100, 1900)
        events = [third, first, {"type": "tool_result", "seq": 3}, second]
        self.assertEqual(reread_waste(events), {
            "turns": 1, "tokens": 500, "seconds_est": 500 / 420,
            "by_turn": [{"seq": 4, "role": "solo", "turn": 2, "tokens": 500}],
        })

    def test_clamps_negative_new_tokens_and_requires_more_than_200(self):
        first = turn(1, 1, 1000, 500, None)
        exact = turn(2, 2, 1200, 10, 1000)
        above = turn(2, 2, 1200, 10, 999)
        self.assertEqual(reread_waste([first, exact])["tokens"], 0)
        self.assertEqual(reread_waste([first, above])["tokens"], 201)

    def test_ignores_history_replacements_roles_gaps_and_missing_cache(self):
        first = turn(4, 1, 1000, 500, None)
        second = turn(9, 2, 1500, 10, 0)
        scenarios = (
            [first, second, {"type": "messages_replaced", "seq": 6}],
            [first, turn(9, 2, 1500, 10, 0, role="worker")],
            [first, turn(9, 3, 1500, 10, 0)],
            [first, turn(9, 2, 1500, 10, None)],
            [first, turn(6, 1, 50, 40, None, role="worker"), second],
            [],
        )
        empty = {"turns": 0, "tokens": 0, "seconds_est": 0.0, "by_turn": []}
        for events in scenarios:
            with self.subTest(events=events):
                self.assertEqual(reread_waste(events), empty)
        outside = [first, second, {"type": "messages_replaced", "seq": 10}]
        self.assertEqual(reread_waste(outside)["tokens"], 1500)

    def test_recorded_session_when_available(self):
        log = Path(__file__).resolve().parents[1] / "workspaces/20261210-143456-2abac4/events.jsonl"
        if not log.is_file():
            self.skipTest("local session log is absent")
        with log.open(encoding="utf-8") as stream:
            result = reread_waste([json.loads(line) for line in stream if line.strip()])
        self.assertEqual((result["turns"], result["tokens"]), (11, 52267))
