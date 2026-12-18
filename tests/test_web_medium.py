"""Fast, model-free tests for the daily web exam, including negative grading controls."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.overnight_eval import grade, load_tasks
from src.verifiers.browser_capture import _validate_request


class WebMediumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = load_tasks(Path(__file__).resolve().parents[1] / "eval/harness_tasks/web_medium.py")

    def test_task_contract(self):
        self.assertEqual({t["id"] for t in self.tasks}, {"medium_dog", "medium_game", "medium_dashboard"})
        self.assertEqual(len(self.tasks), 3)
        for task in self.tasks:
            with self.subTest(task=task["id"]):
                self.assertEqual(task["mode"], "solo")
                self.assertEqual(task["deadline_s"], 1800)
                self.assertTrue(task["review"])
                web = next(c for c in task["checks"] if c["type"] == "web")
                self.assertEqual(web["animated"], task["id"] != "medium_dashboard")
                self.assertIn(web["path"], task["turns"][0])
                for name in web["required_ids"]:
                    self.assertIn("（" + name + "）", task["turns"][0])
                shots = [c for c in task["checks"] if c["type"] == "storyboard"]
                self.assertEqual({(c["width"], c["height"]) for c in shots}, {(960, 540), (390, 844)})
                for c in shots:
                    self.assertTrue(c["no_scrollbars"])
                    self.assertIsNone(_validate_request("", c["width"], c["height"],
                                                        [int(1000*t) for t in c["times"]], c["clicks"], 30))
                    for at, target in c["clicks"]:
                        self.assertIn(target, web["required_ids"])
                        self.assertLess(at, 1000*c["times"][-1])

    def test_missing_page_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in self.tasks:
                for check in task["checks"]:
                    result = grade(check, root, "", [], root)
                    self.assertNotIn("grader_error", result)
                    self.assertFalse(result["ok"])

    def test_dog_range_and_offline_checks(self):
        task = next(t for t in self.tasks if t["id"] == "medium_dog")
        checks = [c for c in task["checks"] if c["type"] == "file_has"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / "index.html"
            good = "<canvas>小狗</canvas><input type='range' id='speed'>"
            for text, expected in [(good, True), (good.replace("range", "text"), False),
                                   (good + '<script src="https://example.org/d.js"></script>', False)]:
                page.write_text(text, encoding="utf-8")
                self.assertEqual(all(grade(c, root, "", [], root)["ok"] for c in checks), expected)

    def test_dashboard_totals_and_peak(self):
        task = next(t for t in self.tasks if t["id"] == "medium_dashboard")
        check = next(c for c in task["checks"] if c["type"] == "json_equals")
        truth = dict(north=133, south=98, total=231, peak_day=5, peak=41)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for values, expected in [(truth, True), (dict(truth, peak_day=7), False),
                                     (dict(truth, total=230), False)]:
                (root / "summary.json").write_text(json.dumps(values))
                self.assertEqual(grade(check, root, "", [], root)["ok"], expected)
