"""12-11 fixes from the 12-10 octopus run: offline browser libraries, no empty answer at the turn limit, and a
file outline after compaction."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness import tools as T  # noqa: E402
from src.harness import web_vendor  # noqa: E402
from src.harness.agent_loop import AgentConfig, limit_report, run_agent, workspace_file_map  # noqa: E402
from src.harness.sessions import STATUSES  # noqa: E402
from src.harness.workspace import Workspace  # noqa: E402
from src.verifiers.sandbox import find_node_executable  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402

THREE_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"></head><body>
<canvas id="c" width="320" height="240"></canvas>
<script src="vendor/three.js"></script><script src="vendor/three-orbit-controls.js"></script>
<script>
const r = new THREE.WebGLRenderer({canvas: document.getElementById('c')});
const s = new THREE.Scene(); const cam = new THREE.PerspectiveCamera(50, 4 / 3, 0.1, 100); cam.position.z = 4;
const ctl = new THREE.OrbitControls(cam, r.domElement);
s.add(new THREE.AmbientLight(0xffffff, 0.5));
const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({color: 0x44aa88}));
s.add(m);
function loop(t) { MOVE ctl.update(); r.render(s, cam); requestAnimationFrame(loop); }
requestAnimationFrame(loop);
</script></body></html>"""

NEEDS_NODE = unittest.skipUnless(find_node_executable(), "node is needed for the page checker")


class OfflineLibraryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Workspace(Path(self.tmp.name))
        self.ctx = T.ToolContext(workspace=self.ws)

    def tearDown(self):
        self.tmp.cleanup()

    def files(self):
        return {rel for rel, _ in self.ws.files()}

    def test_vendor_files_match_manifest(self):
        manifest = json.loads((web_vendor.VENDOR_DIR / "MANIFEST.json").read_text())
        import hashlib
        for name in web_vendor.LIBS:
            data = (web_vendor.VENDOR_DIR / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), manifest["files"][name], name)
            self.assertNotIn(b"import ", data[:200])  # classic scripts, not ES modules

    def test_writing_a_page_copies_the_libraries_it_loads(self):
        res = T.execute("write_file", self.ctx, {"path": "site/index.html", "content": THREE_PAGE})
        self.assertIn("copied offline libraries", res.text)
        self.assertTrue({"site/vendor/three.js", "site/vendor/three-orbit-controls.js"} <= self.files())
        again = T.execute("edit_file", self.ctx, {"path": "site/index.html", "old": "0x44aa88", "new": "0x4488aa"})
        self.assertNotIn("copied", again.text)  # already there

    def test_search_and_sandbox_copies_skip_library_files(self):
        T.execute("write_file", self.ctx, {"path": "index.html", "content": THREE_PAGE})
        hits = T.execute("search_files", self.ctx, {"text": "WebGLRenderer"}).text
        self.assertIn("index.html", hits)
        self.assertNotIn("vendor/three.js", hits)
        self.assertNotIn("vendor/three.js", self.ws.snapshot())

    @NEEDS_NODE
    def test_three_scene_runs_in_the_checker_and_motion_is_real(self):
        moving = THREE_PAGE.replace("MOVE", "m.rotation.y = t / 1000;")
        T.execute("write_file", self.ctx, {"path": "index.html", "content": moving})
        res = T.execute("check_web", self.ctx, {"path": "index.html", "animated": True})
        self.assertTrue(res.ok, res.text)
        T.execute("write_file", self.ctx, {"path": "still.html", "content": THREE_PAGE.replace("MOVE", "")})
        still = T.execute("check_web", self.ctx, {"path": "still.html", "animated": True})
        self.assertFalse(still.ok)
        self.assertIn("js_dynamic_motion", still.text)
        self.assertNotIn("js_runtime_ok", still.text.split("\n")[0])

    @NEEDS_NODE
    def test_chart_d3_and_matter_pages_pass(self):
        pages = {
            "chart.js": "<canvas id='c' width='300' height='200'></canvas><script src='vendor/chart.js'></script><script>"
                        "const ch=new Chart(document.getElementById('c'),{type:'bar',data:{labels:['a','b'],datasets:"
                        "[{label:'x',data:[1,2]}]},options:{animation:false,responsive:false}});let t=0;function f(){t++;"
                        "ch.data.datasets[0].data=[t%5,2];ch.update('none');requestAnimationFrame(f);}"
                        "requestAnimationFrame(f);</script>",
            "d3.js": "<svg id='s' width='300' height='200'></svg><script src='vendor/d3.js'></script><script>"
                     "const c=d3.select('#s').append('circle').attr('r',9).attr('cy',50);let t=0;function f(){t++;"
                     "c.attr('cx',20+t%100);requestAnimationFrame(f);}requestAnimationFrame(f);</script>",
            "matter.js": "<canvas id='c' width='300' height='200'></canvas><script src='vendor/matter.js'></script><script>"
                         "const E=Matter.Engine.create(),b=Matter.Bodies.circle(150,20,9);Matter.Composite.add(E.world,b);"
                         "const x=document.getElementById('c').getContext('2d');function f(){Matter.Engine.update(E,16);"
                         "x.clearRect(0,0,300,200);x.beginPath();x.arc(b.position.x,b.position.y,9,0,6.3);x.fill();"
                         "requestAnimationFrame(f);}requestAnimationFrame(f);</script>",
        }
        for name, body in pages.items():
            with self.subTest(name):
                path = name.replace(".js", ".html")
                T.execute("write_file", self.ctx, {"path": path, "content": f"<!DOCTYPE html><html><body>{body}</body></html>"})
                res = T.execute("check_web", self.ctx, {"path": path, "animated": True})
                self.assertTrue(res.ok, res.text)

    def test_url_rule_still_applies_to_the_page_and_points_to_local_copies(self):
        page = ("<!DOCTYPE html><html><body><script src='https://cdn.example/three.js'></script>"
                "<script>1</script></body></html>")
        T.execute("write_file", self.ctx, {"path": "cdn.html", "content": page})
        res = T.execute("check_web", self.ctx, {"path": "cdn.html"})
        self.assertFalse(res.ok)
        self.assertIn("no:https://", res.text)
        self.assertIn("vendor/three.js", res.text)

    def test_missing_local_script_is_reported(self):
        T.execute("write_file", self.ctx, {"path": "m.html",
                                           "content": "<!DOCTYPE html><html><body><script src='app.js'></script></body></html>"})
        res = T.execute("check_web", self.ctx, {"path": "m.html"})
        self.assertFalse(res.ok)
        self.assertIn("missing local script: app.js", res.text)

    def test_inlining_keeps_urls_and_paths_outside_the_folder_untouched(self):
        page = ("<script src='../x.js'></script><script src='/abs.js'></script>"
                "<script src='https://a.b/c.js'></script><script type='module' src='m.js'></script>")
        html, missing = web_vendor.inline_local_scripts(self.ws, "index.html", page)
        self.assertEqual(html, page)
        self.assertEqual(missing, [])


    def test_tampered_library_copy_is_restored(self):
        self.ws.write_text("vendor/three.js", "window.THREE = {};  // model-written stub")
        res = T.execute("write_file", self.ctx, {"path": "index.html", "content": THREE_PAGE})
        self.assertIn("vendor/three.js", res.text)
        self.assertEqual(self.ws.read_bytes("vendor/three.js", max_bytes=4 << 20),
                         (web_vendor.VENDOR_DIR / "three.js").read_bytes())

    @NEEDS_NODE
    def test_library_strings_do_not_satisfy_ids_or_hide_urls(self):
        page = ("<!DOCTYPE html><html><body><canvas id='c'></canvas><script src='vendor/chart.js'></script>"
                "<script src='app.js'></script></body></html>")
        self.ws.write_text("app.js", "fetch('https://example.com/x');")
        T.execute("write_file", self.ctx, {"path": "p.html", "content": page})
        res = T.execute("check_web", self.ctx, {"path": "p.html", "required_ids": ["pie"]})
        self.assertFalse(res.ok)
        self.assertIn("id:pie", res.text)          # chart.js contains id="pie" internally
        self.assertIn("no:https://", res.text)     # the model's own script still counts

    def test_deferred_scripts_run_after_the_body(self):
        self.ws.write_text("app.js", "init();")
        page = "<html><head><script defer src='app.js'></script></head><body><div id='x'></div></body></html>"
        html, _ = web_vendor.inline_local_scripts(self.ws, "index.html", page)
        self.assertLess(html.index("<div id='x'>"), html.index("init();"))
        self.assertLess(html.index("init();"), html.index("</body>"))


class LimitAndOutlineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_turn_limit_hands_over_instead_of_an_empty_answer(self):
        def respond(body):
            turn = 1 + sum(m["role"] == "assistant" for m in body["messages"])
            calls = [("write_file", json.dumps({"path": "index.html", "content": f"<html><body>{turn}</body></html>"}))]
            return {"reasoning": "working", "content": "", "tool_calls": calls}

        with FakeLlamaServer(respond=respond) as fake:
            client = DeepConfClient(fake.base_url, {})
            result = run_agent(client, "Build a page.", AgentConfig(max_turns=8, limit_handover=True),
                               base=self.base, task_id="t1")
            bodies = [r["body"] for r in fake.requests if r["path"].startswith("/v1/chat")]
        self.assertEqual(result.status, "max_turns")
        self.assertIn("轮数上限", result.answer)
        self.assertIn("index.html", result.answer)
        self.assertIn("继续", result.answer)
        warned = [i for i, b in enumerate(bodies) if any("turns are left" in str(m.get("content")) for m in b["messages"])]
        self.assertEqual(warned[:1], [5])  # the request for turn 6 carries the note written after turn 5

    def test_limit_report_lists_checklist_and_last_check(self):
        ws = Workspace(self.base / "ws")
        ws.write_text("a.py", "x = 1\n")
        text = limit_report("budget", 12, ws, [{"text": "write a", "status": "done"}],
                            [{"tool": "run_tests", "ok": False, "target": "t.py", "detail": " (ran 1, failures 1)"}])
        self.assertIn("生成额度", text)
        self.assertIn("✓ write a", text)
        self.assertIn("run_tests t.py 未通过", text)

    def test_hand_over_only_for_top_level_runs(self):
        def respond(body):
            return {"reasoning": "working", "content": "",
                    "tool_calls": [("list_files", "{}")]}
        with FakeLlamaServer(respond=respond) as fake:
            client = DeepConfClient(fake.base_url, {})
            result = run_agent(client, "x", AgentConfig(max_turns=2), base=self.base, task_id="t2")
        self.assertEqual((result.status, result.answer), ("max_turns", ""))

    def test_unfinished_is_a_session_status(self):
        self.assertIn("incomplete", STATUSES)

    def test_file_map_outlines_code_and_flags_duplicates(self):
        ws = Workspace(self.base / "ws")
        ws.write_text("index.html", "<html>\n<style></style>\n<script>\nfunction buildOcean(){}\n"
                                    "const lerp = (a, b) => a;\nfunction buildOcean(){}\n</script>\n</html>\n")
        ws.write_text("tool.py", "import os\n\ndef main():\n    pass\n\nclass Thing:\n    def m(self):\n        pass\n")
        ws.write_bytes("vendor/three.js", b"function hidden(){}")
        outline = workspace_file_map(ws)
        self.assertIn("index.html (8 lines", outline)
        self.assertIn("L4 buildOcean", outline)
        self.assertIn("L5 lerp", outline)
        self.assertIn("DEFINED MORE THAN ONCE: buildOcean (lines 4, 6)", outline)
        self.assertIn("L3 main", outline)
        self.assertIn("L6 Thing", outline)
        self.assertNotIn("L7 m", outline)  # methods are not top level
        self.assertNotIn("hidden", outline)


if __name__ == "__main__":
    unittest.main()
