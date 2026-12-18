"""The engine profile is picked per message (images -> Vision, Ultra/Max -> Balanced, short solo work -> Turbo)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.server.auto_profile import CHEAP_SWITCH_TOKENS, choose_profile  # noqa: E402


def pick(current, mode="quick", effort="high", images=False, session_images=False, tokens=0):
    return choose_profile(current, mode=mode, effort=effort, has_images=images,
                          session_has_images=session_images, prompt_tokens=tokens)


class AutoProfileTests(unittest.TestCase):
    def test_required_switches(self):
        for current in ("balanced", "turbo", "vision"):
            with self.subTest(current=current):
                self.assertEqual((pick(current, images=True).target, pick(current, images=True).required),
                                 ("vision", True))
                self.assertEqual(pick(current, mode="ultra").target, "balanced")
                self.assertTrue(pick(current, mode="ultra").required)
                self.assertEqual(pick(current, effort="max").target, "balanced")
        # images win over Max: the client steps Max down before sending images
        self.assertEqual(pick("balanced", images=True, effort="max").target, "vision")

    def test_solo_work_goes_to_turbo_only_while_cheap(self):
        self.assertEqual(pick("balanced", mode="solo").target, "turbo")
        self.assertFalse(pick("balanced", mode="solo").required)
        self.assertEqual(pick("balanced", mode="solo", tokens=CHEAP_SWITCH_TOKENS).target, "turbo")
        self.assertEqual(pick("balanced", mode="solo", tokens=CHEAP_SWITCH_TOKENS + 1).target, "balanced")
        self.assertEqual(pick("turbo", mode="solo", tokens=90000).target, "turbo")

    def test_chats_holding_images_go_back_to_vision_while_cheap(self):
        for mode in ("quick", "solo"):
            with self.subTest(mode=mode):
                self.assertEqual(pick("vision", mode=mode, session_images=True, tokens=90000).target, "vision")
                self.assertEqual(pick("balanced", mode=mode, session_images=True).target, "vision")
                self.assertEqual(pick("turbo", mode=mode, session_images=True,
                                      tokens=CHEAP_SWITCH_TOKENS + 1).target, "turbo")
        self.assertEqual(pick("vision", mode="solo", session_images=False).target, "turbo")

    def test_plain_chat_never_switches(self):
        for current in ("balanced", "turbo", "vision"):
            with self.subTest(current=current):
                self.assertEqual(pick(current, mode="quick", tokens=0).target, current)


if __name__ == "__main__":
    unittest.main()
