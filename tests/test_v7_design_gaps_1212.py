"""12-12 design-gap fixes found in the octopus run (workspaces/20261212-053253-dfb96e): library notes instead of probe
pages, an outline that knows element ids and prototype methods, a finish window that survives misremembered ids, a pause
check that says what kept moving, and a _scratch/ folder for trial files."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness import tools as T  # noqa: E402
from src.harness import web_vendor  # noqa: E402
from src.harness.agent_loop import AgentConfig, limit_report, run_agent, workspace_file_map  # noqa: E402
from src.harness.workspace import Workspace  # noqa: E402
from src.verifiers.sandbox import find_node_executable  # noqa: E402
from tests.test_v7_loop_freedom import ScriptedModel, tool  # noqa: E402

NODE = find_node_executable()
NEEDS_NODE = unittest.skipUnless(NODE, "node is needed for the page checker")

PAUSE_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"></head><body>
<canvas id="scene" width="200" height="100"></canvas>
<div id="toast" style="opacity:0"></div>
<button id="btnPause">暂停</button>
<script>
const ctx = document.getElementById('scene').getContext('2d');
const toast = document.getElementById('toast');
let paused = false, x = 0, fade = 0;
document.getElementById('btnPause').addEventListener('click', function () {
  paused = !paused; toast.textContent = paused ? '已暂停' : '继续'; fade = 1;
});
function loop() {
  if (!paused || KEEP_MOVING) x += 1;
  if (fade > 0) { fade -= 0.05; toast.style.opacity = fade.toFixed(2); }
  ctx.clearRect(0, 0, 200, 100); ctx.fillRect(x % 200, 40, 10, 10);
  requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
</script></body></html>"""


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ws = Workspace(Path(tmp.name) / "files")
        self.ctx = T.ToolContext(workspace=self.ws)


class LibraryNotesTests(Base):
    def test_notes_name_the_version_and_the_renamed_apis(self):
        self.assertIn("r187", web_vendor.LIBS_NOTE)
        self.assertIn("outputColorSpace", web_vendor.LIBS_NOTE)
        self.assertIn("r187", T.TOOLS["check_web"].description)

    def test_reading_a_library_returns_the_summary_not_its_source(self):
        res = T.execute("read_file", self.ctx, {"path": "vendor/three.js"})
        self.assertTrue(res.ok)
        self.assertIn("verified library", res.text)
        self.assertIn("GLTFLoader", res.text)
        chart = T.execute("read_file", self.ctx, {"path": "js/vendor/chart.js"})
        self.assertIn("Chart.js 4.6", chart.text)
        self.assertNotIn("Three.js notes", chart.text)
        self.ws.write_text("js/main.js", "let a = 1;\n")
        self.assertIn("let a = 1;", T.execute("read_file", self.ctx, {"path": "js/main.js"}).text)

    @NEEDS_NODE
    def test_notes_match_the_bundled_file(self):
        import subprocess
        script = ("globalThis.window=globalThis;globalThis.self=globalThis;const vm=require('vm'),fs=require('fs');"
                  "vm.runInThisContext(fs.readFileSync(process.argv[1],'utf8'));"
                  "vm.runInThisContext(fs.readFileSync(process.argv[2],'utf8'));"
                  "process.stdout.write(JSON.stringify({rev:THREE.REVISION,keys:Object.keys(THREE)}))")
        out = subprocess.run([NODE, "-e", script, str(web_vendor.VENDOR_DIR / "three.js"),
                              str(web_vendor.VENDOR_DIR / "three-orbit-controls.js")],
                             capture_output=True, text=True, timeout=60, check=True)
        info = json.loads(out.stdout)
        self.assertEqual(info["rev"], "187")
        keys = set(info["keys"])
        for name in ("CapsuleGeometry", "TubeGeometry", "LatheGeometry", "CatmullRomCurve3", "InstancedMesh",
                     "BatchedMesh", "ShaderMaterial", "MeshPhysicalMaterial", "PMREMGenerator", "AgXToneMapping",
                     "NeutralToneMapping", "Timer", "Clock", "SRGBColorSpace", "OrbitControls"):
            self.assertIn(name, keys)
        for name in ("GLTFLoader", "EffectComposer", "Sky", "Water", "RoomEnvironment", "FontLoader",
                     "sRGBEncoding", "Geometry", "Face3"):
            self.assertNotIn(name, keys)


class OutlineTests(Base):
    def test_prototype_and_class_methods_ids_scripts_and_scratch(self):
        self.ws.write_text("index.html", '<html><body>\n<div id="hud"></div><button id=\'btnPause\'>x</button>\n'
                                         '<script src="vendor/three.js"></script>\n<script src="js/main.js"></script>\n'
                                         "</body></html>\n")
        self.ws.write_text("js/main.js", "function App() {}\nApp.prototype._tick = function () {\n  if (x) {\n  }\n};\n"
                                         "U.lerp = (a, b, t) => a;\nclass Sea {\n  apply(b) {\n  }\n}\n"
                                         "var O = {\n  init: function () {}\n};\n")
        self.ws.write_text("_scratch/probe.html", "<html><body id='probe'></body></html>")
        self.ws.write_text("_scratch/probe2.html", "<html></html>")
        outline = workspace_file_map(self.ws)
        for part in ("L2 App._tick", "L6 U.lerp", "L8 apply", "L12 init", "ids: hud, btnPause",
                     "<script vendor/three.js>", "<script js/main.js>", "_scratch/ (2 trial files"):
            self.assertIn(part, outline)
        self.assertNotIn("L3 if", outline)
        self.assertNotIn("probe", outline)

    def test_limit_report_leaves_out_scratch_files(self):
        self.ws.write_text("index.html", "<html></html>")
        self.ws.write_text("_scratch/probe.html", "<html></html>")
        report = limit_report("turn_limit", 40, self.ws, [], [])
        self.assertIn("index.html", report)
        self.assertNotIn("probe", report)


@NEEDS_NODE
class CheckerMessageTests(Base):
    def test_failed_ids_list_the_ids_the_page_has(self):
        self.ws.write_text("index.html", '<!DOCTYPE html><html><body><div id="hud"></div></body></html>')
        res = T.execute("check_web", self.ctx, {"path": "index.html", "required_ids": ["hudTitle"]})
        self.assertFalse(res.ok)
        self.assertIn("Element ids in this page: hud", res.text)
        self.assertEqual(res.data["page_ids"], ["hud"])

    def test_pause_ignores_a_toast_but_names_what_kept_moving(self):
        self.ws.write_text("ok.html", PAUSE_PAGE.replace("KEEP_MOVING", "false"))
        ok = T.execute("check_web", self.ctx, {"path": "ok.html", "animated": True})
        self.assertTrue(ok.ok, ok.text)
        self.ws.write_text("bad.html", PAUSE_PAGE.replace("KEEP_MOVING", "true"))
        bad = T.execute("check_web", self.ctx, {"path": "bad.html", "animated": True})
        self.assertFalse(bad.ok)
        self.assertIn("js_pause_works", bad.text)
        self.assertIn("canvas#scene frames", bad.text)
        self.assertNotIn("#toast", bad.text.split("\n")[1])


class FinishWindowIdTests(Base):
    def run_steps(self, steps, verdicts, task="Build an HTML page with a night mode."):
        self.ws.write_text("index.html", "page")
        verdicts = iter(verdicts)
        original = T.execute

        def execute(name, ctx, args):
            if name == "check_web":
                failed = next(verdicts)
                return T.ToolResult("pass" if not failed else "[FAILED] " + ", ".join(failed), ok=not failed,
                                    data={"failed": failed, "page_ids": ["scene", "btnNight"]})
            return original(name, ctx, args)

        model = ScriptedModel(steps)
        with patch.object(T, "execute", execute):
            result = run_agent(model, task, AgentConfig(web_finish_turns=3), workspace=self.ws)
        return result, model

    def steps(self):
        return [[tool("check_web", path="index.html", required_ids=["scene"])],
                [tool("check_web", path="index.html", required_ids=["hudTitle"])],
                [tool("read_file", path="index.html")],
                [tool("read_file", path="index.html", start_line=1)],
                "Done."]

    def test_unknown_ids_keep_the_window(self):
        result, model = self.run_steps(self.steps(), [[], ["id:hudTitle"], []])
        self.assertIn("never in the page", model.prompts[2][-1]["content"])
        self.assertEqual(model.options[-1].get("tool_choice"), "none")
        self.assertEqual(result.status, "done")

    def test_ids_the_user_named_still_reopen_work(self):
        steps = self.steps()
        result, model = self.run_steps(steps, [[], ["id:hudTitle"]],
                                       task="Build an HTML page with a header id hudTitle.")
        self.assertNotIn("never in the page", model.prompts[2][-1]["content"])
        self.assertTrue(all("tool_choice" not in options for options in model.options))


if __name__ == "__main__":
    unittest.main()


class NamedEntryPageTests(Base):
    """12-12 real run: the page was dog-chase.html, so neither the finish window nor the screenshot review ran."""

    def run_pages(self, files, checked):
        for rel in files:
            self.ws.write_text(rel, "<html></html>")
        seen = []
        original = T.execute

        def execute(name, ctx, args):
            if name == "check_web":
                return T.ToolResult("pass", ok=True, data={"failed": [], "page_ids": []})
            return original(name, ctx, args)

        def review(deadline, path):
            seen.append(path)
            return {"ok": True, "defects": [], "missing": []}

        model = ScriptedModel([[tool("check_web", path=p)] for p in checked] + ["Done."])
        with patch.object(T, "execute", execute):
            result = run_agent(model, "Build an HTML page with a dog.", AgentConfig(web_finish_turns=3, web_final_review=review),
                               workspace=self.ws)
        return result, model, seen

    def test_a_differently_named_page_is_the_entry_when_there_is_no_index(self):
        result, model, seen = self.run_pages(["dog-chase.html"], ["dog-chase.html"])
        self.assertIn("dog-chase.html passed its web checks", model.prompts[1][-1]["content"])
        self.assertEqual((result.status, seen), ("done", ["dog-chase.html"]))

    def test_probe_and_scratch_pages_never_become_the_entry(self):
        result, model, seen = self.run_pages(["probe2.html", "_scratch/x.html"], ["probe2.html", "_scratch/x.html"])
        self.assertTrue(all("passed its web checks" not in str(p[-1]["content"]) for p in model.prompts))
        self.assertEqual(seen, [])

    def test_index_wins_over_other_pages(self):
        result, model, seen = self.run_pages(["index.html", "other.html"], ["other.html", "index.html"])
        self.assertNotIn("passed its web checks", model.prompts[1][-1]["content"])
        self.assertIn("index.html passed its web checks", model.prompts[2][-1]["content"])
        self.assertEqual(seen, ["index.html"])
