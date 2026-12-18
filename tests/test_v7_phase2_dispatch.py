"""Phase 2-3: work orders and the host's review (anti over-splitting, no nesting, ownership locks)."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness import dispatch as D  # noqa: E402
from src.harness import tools as T  # noqa: E402
from src.harness.workspace import Workspace  # noqa: E402


def task(name, owns, accept=None, effort="high", **extra):
    return dict(name=name, goal=f"build {name}", owns=owns, effort=effort,
                acceptance=accept if accept is not None else [{"tool": "run_tests", "path": f"tests/test_{name}.py"}],
                **extra)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Workspace(Path(self.tmp.name) / "files")
        self.ws.write_text("BRIEF.md", "Scene API: register(id, draw(ctx, t)). Units: px. Duration 60 s.\n")

    def tearDown(self):
        self.tmp.cleanup()

    def review(self, tasks, role="main", waves=0, brief="BRIEF.md"):
        return D.review({"brief_file": brief, "tasks": tasks}, self.ws, caller_role=role, waves_used=waves)

    def errors(self, *args, **kwargs):
        order, errors = self.review(*args, **kwargs)
        self.assertIsNone(order)
        return " | ".join(errors)

    def test_valid_order_is_normalized(self):
        order, errors = self.review([
            task("ui", ["ui/", "tests/test_ui.py"]),
            task("engine", ["engine.js", "tests/test_engine.py"], effort="xhigh", reads=["BRIEF.md"]),
        ])
        self.assertEqual(errors, [])
        self.assertEqual([t.name for t in order.tasks], ["ui", "engine"])
        self.assertEqual(order.tasks[0].owns, ["ui/", "tests/test_ui.py"])
        self.assertEqual(order.tasks[1].effort, "xhigh")
        self.assertIn("Units: px", order.brief)

    def test_shared_reads_skip_oversized_and_missing_files(self):
        reads = ["a.md", "b_missing.md", "m_large.md", "z.md"]
        self.ws.write_text("a.md", "文" * 5000)
        self.ws.write_text("m_large.md", "文" * 5000)
        self.ws.write_text("z.md", "small last file")
        order, errors = self.review([
            task("ui", ["ui/", "tests/test_ui.py"], reads=reads),
            task("engine", ["engine.js", "tests/test_engine.py"], reads=reads),
        ])
        self.assertEqual(errors, [])
        shared = D.shared_read_files(order, self.ws)
        self.assertEqual(shared, {"a.md": "文" * 5000, "z.md": "small last file"})
        prompt = D.sub_prompt(order, order.tasks[0], shared_reads=shared)
        self.assertIn("Useful files to read first: b_missing.md, m_large.md", prompt)
        self.assertIn("small last file", prompt)

    def test_more_than_four_is_refused(self):
        text = self.errors([task(f"t{i}", [f"m{i}.js", f"tests/test_t{i}.py"]) for i in range(5)])
        self.assertIn("at most 4 sub-agents", text)

    def test_overlapping_ownership_is_refused(self):
        text = self.errors([task("a", ["src/", "tests/test_a.py"]), task("b", ["src/game.js", "tests/test_b.py"])])
        self.assertIn("both own src/", text)
        text = self.errors([task("a", ["x.js", "tests/test_a.py"]), task("b", ["./x.js", "tests/test_b.py"])])
        self.assertIn("both own x.js", text)

    def test_missing_or_foreign_acceptance_is_refused(self):
        self.assertIn("acceptance is missing", self.errors([task("a", ["a.js"], accept=[])]))
        text = self.errors([task("a", ["a.js"], accept=[{"tool": "run_tests", "path": "tests/test_other.py"}])])
        self.assertIn("neither owned by this task nor already present", text)
        text = self.errors([task("a", ["a.js"], accept=[{"tool": "eyeball", "path": "a.js"}])])
        self.assertIn("tool one of", text)
        self.ws.write_text("tests/test_shared.py", "import unittest\n")
        order, errors = self.review([task("a", ["a.js"], accept=[{"tool": "run_tests", "path": "tests/test_shared.py"}])])
        self.assertEqual(errors, [], "an existing file may be the acceptance check")

    def test_effort_names_medium_explicitly(self):
        self.assertIn("'medium' does not exist", self.errors([task("a", ["a.js", "tests/test_a.py"], effort="medium")]))
        self.assertIn("low, high or xhigh", self.errors([task("a", ["a.js", "tests/test_a.py"], effort="off")]))

    def test_no_nesting_and_wave_limit(self):
        good = [task("a", ["a.js", "tests/test_a.py"])]
        self.assertIn("only the coordinator", self.errors(good, role="sub_a"))
        self.assertIn("dispatch limit", self.errors(good, waves=3))

    def test_brief_rules(self):
        self.assertIn("write the shared brief first", self.errors([task("a", ["a.js", "tests/test_a.py"])], brief="NOPE.md"))
        self.assertIn("read-only for sub-agents", self.errors([task("a", ["BRIEF.md", "tests/test_a.py"])]))
        self.ws.write_text("BIG.md", "x" * (D.MAX_BRIEF_CHARS + 1))
        self.assertIn("keep it under", self.errors([task("a", ["a.js", "tests/test_a.py"])], brief="BIG.md"))

    def test_bad_names_paths_and_fields(self):
        text = self.errors([task("UI Team", ["../x.js"]), task("b", ["b.js", "tests/test_b.py"], colour="red")])
        self.assertIn("short lowercase id", text)
        self.assertIn("'..'", text)
        self.assertIn("unknown field(s) ['colour']", text)
        self.assertIn("used twice", self.errors([task("a", ["a.js", "tests/test_a.py"]),
                                                 task("a", ["b.js", "tests/test_b.py"])]))

    def test_sibling_prompts_share_an_identical_prefix(self):
        order, _ = self.review([{**task("ui", ["ui/", "tests/test_ui.py"]), "goal": "x" * 2500},
                                task("core", ["core.js", "tests/test_core.py"])])
        self.assertIsNotNone(order, "a 2500-char goal is allowed under the 4000-char limit")
        a, b = (D.sub_prompt(order, t, workspace_files=["BRIEF.md", "src/app.js"]) for t in order.tasks)
        shared = a[:a.index("YOUR JOB")]
        self.assertTrue(b.startswith(shared))
        self.assertIn("Units: px", shared)
        self.assertIn("Current workspace files: BRIEF.md, src/app.js", shared)
        self.assertIn("You may write ONLY these files/folders: ui/, tests/test_ui.py", a)


class WriteScopeTests(unittest.TestCase):
    def test_sub_agents_can_only_write_what_they_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp) / "files")
            ws.write_text("BRIEF.md", "shared")
            ctx = T.ToolContext(ws, write_scope=["ui/", "tests/test_ui.py"])
            self.assertTrue(T.execute("write_file", ctx, {"path": "ui/menu.js", "content": "x"}).ok)
            self.assertTrue(T.execute("write_file", ctx, {"path": "tests/test_ui.py", "content": "x"}).ok)
            for path in ("engine.js", "BRIEF.md", "tests/test_engine.py", "uix/a.js"):
                res = T.execute("write_file", ctx, {"path": path, "content": "x"})
                self.assertFalse(res.ok, path)
                self.assertIn("you may only write inside", res.text)
            res = T.execute("edit_file", ctx, {"path": "BRIEF.md", "old": "shared", "new": "changed"})
            self.assertIn("you may only write inside", res.text)
            self.assertEqual(ws.read_text("BRIEF.md"), "shared")
            self.assertTrue(T.execute("read_file", ctx, {"path": "BRIEF.md"}).ok, "reading is allowed")


if __name__ == "__main__":
    unittest.main()
