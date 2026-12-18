"""Regression tests for the offline WebGL shader diagnostics."""
import json
import tempfile
import unittest
from pathlib import Path

from src.harness import tools as T
from src.harness.workspace import Workspace
from src.verifiers.sandbox import find_node_executable
from src.verifiers.svg_runtime import validate_html_svg


@unittest.skipUnless(find_node_executable(), "node is needed for the page checker")
class ShaderCheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Workspace(Path(tmp.name))

    def check_material(self, material, *, lights="", libraries="", animated=True):
        page = """<!DOCTYPE html><html><body><canvas id="canvas" width="320" height="240"></canvas>
        <script src="vendor/three.js"></script>LIBRARIES<script>
        const renderer = new THREE.WebGLRenderer({canvas: document.getElementById('canvas')});
        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(45, 4 / 3, 0.1, 20);
        camera.position.z = 4;
        LIGHTS
        const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), MATERIAL);
        scene.add(mesh);
        function frame(t) {
            mesh.rotation.y = t / 1000;
            renderer.render(scene, camera);
            requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
        </script></body></html>"""
        page = page.replace("LIBRARIES", libraries).replace("LIGHTS", lights).replace("MATERIAL", material)
        self.workspace.write_text("index.html", page)
        return T.execute("check_web", T.ToolContext(self.workspace), {"path": "index.html", "animated": animated})

    def test_custom_three_shader_with_undefined_fails_with_line_number(self):
        result = self.check_material(r"""new THREE.ShaderMaterial({
            vertexShader: 'void main() {\n  gl_Position = ' + undefined + ';\n}',
            fragmentShader: 'void main() { gl_FragColor = vec4(1.0); }',
        })""", animated=False)
        self.assertFalse(result.ok)
        self.assertEqual(result.data["failed"], ["webgl_shaders_compile"], result.text)
        self.assertRegex(result.text, r"Vertex shader: ERROR: 0:\d+: 'undefined' : syntax error")

    def test_valid_custom_shader_ignores_comments_and_identifier_substrings(self):
        vertex = """// undefined NaN [object Object] null
        /* multiline comment
           null undefined NaN */
        void /* comment between tokens */ main() {
            float undefinedScale = 1.0;
            gl_Position = projectionMatrix * modelViewMatrix * vec4(position * undefinedScale, 1.0);
        }
        """
        material = ("new THREE.ShaderMaterial({vertexShader: " + json.dumps(vertex)
                    + ", fragmentShader: 'void main() { gl_FragColor = vec4(0.2, 0.4, 0.6, 1.0); }'})")
        result = self.check_material(material)
        self.assertTrue(result.ok, result.text)

    def test_builtin_material_with_lighting_and_controls_passes(self):
        result = self.check_material(
            "new THREE.MeshStandardMaterial({color: 0x44aa88})",
            libraries='<script src="vendor/three-orbit-controls.js"></script>',
            lights="""const controls = new THREE.OrbitControls(camera, renderer.domElement);
            controls.update();
            scene.add(new THREE.AmbientLight(0xffffff, 0.5));""",
        )
        self.assertTrue(result.ok, result.text)

    def test_direct_webgl_reports_bad_values_and_missing_main(self):
        cases = (
            ("/* two\nlines */\nvoid main() { gl_Position = vec4(NaN); }", 3, "'NaN' : syntax error"),
            ("void main() { gl_Position = null; }", 1, "'null' : syntax error"),
            ("void main() { gl_Position = [object Object]; }", 1, "'[object Object]' : syntax error"),
            ("// void main() {}\nvoid helper() {}", 1, "Missing main()"),
        )
        for shader, line, problem in cases:
            with self.subTest(problem=problem):
                page = """<html><body><canvas id="canvas"></canvas><script>
                const gl = document.getElementById('canvas').getContext('webgl2');
                const shader = gl.createShader(gl.VERTEX_SHADER);
                gl.shaderSource(shader, SOURCE);
                gl.compileShader(shader);
                const program = gl.createProgram();
                gl.attachShader(program, shader);
                gl.linkProgram(program);
                if (gl.getShaderParameter(shader, gl.COMPILE_STATUS) !== false ||
                    gl.getProgramParameter(program, gl.LINK_STATUS) !== false ||
                    !gl.getProgramInfoLog(program).includes('Vertex shader')) throw Error('bad shader status');
                </script></body></html>""".replace("SOURCE", json.dumps(shader))
                verdict = validate_html_svg(page, required_ids=[], required_substrings=[], forbidden_substrings=[],
                                            require_svg=False, require_motion=False)
                self.assertTrue(verdict["checks"]["js_runtime_ok"], verdict)
                self.assertFalse(verdict["checks"]["webgl_shaders_compile"], verdict)
                log, = verdict["details"]["webgl_shader_errors"]
                self.assertIn(f"ERROR: 0:{line}:", log)
                self.assertIn(problem, log)
