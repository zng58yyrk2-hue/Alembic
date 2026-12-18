"""Pixel-buffer regressions for the offline canvas command simulator."""
import tempfile
import unittest
from pathlib import Path

from src.harness import tools as T
from src.harness.workspace import Workspace
from src.verifiers.sandbox import find_node_executable


@unittest.skipUnless(find_node_executable(), "node is needed for the page checker")
class CanvasPixelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Workspace(Path(temp.name))

    def check_page(self, script, *, animated=True, extra=""):
        self.workspace.write_text("index.html", "<!DOCTYPE html><html><body>"
                                  '<canvas id="canvas" width="32" height="32"></canvas>'
                                  f"{extra}<script>{script}</script></body></html>")
        return T.execute("check_web", T.ToolContext(self.workspace),
                         {"path": "index.html", "animated": animated})

    def test_texture_created_from_image_data_can_animate_after_the_first_64_bytes(self):
        result = self.check_page("""
            const ctx = document.getElementById('canvas').getContext('2d');
            ctx.fillStyle = '#ccc';
            ctx.fillRect(0, 0, 32, 32);
            const img = ctx.getImageData(0, 0, 32, 32);
            for (let i = 0; i < img.data.length; i += 4) {
                img.data[i] = (i / 4) % 256;
                img.data[i + 3] = 255;
            }
            let frame = 0;
            function draw() {
                img.data[img.data.length - 4] = ++frame;
                ctx.putImageData(img, 0, 0);
                requestAnimationFrame(draw);
            }
            requestAnimationFrame(draw);
        """)
        self.assertTrue(result.ok, result.text)

    def test_repeated_pixel_writes_are_static_even_on_two_canvases(self):
        result = self.check_page("""
            const ctx = document.getElementById('canvas').getContext('2d');
            const other = document.getElementById('other').getContext('2d');
            const img = ctx.createImageData(32, 32);
            img.data.fill(200);
            let frame = 0;
            function draw() {
                ctx.setTransform(1, 0, 0, 1, ++frame, 0);
                ctx.globalAlpha = (frame % 8) / 8;
                ctx.putImageData(img, 0, 0);
                other.putImageData(img, 0, 0);
                requestAnimationFrame(draw);
            }
            requestAnimationFrame(draw);
        """, extra='<canvas id="other" width="32" height="32"></canvas>')
        self.assertFalse(result.ok, result.text)
        self.assertEqual(result.data["failed"], ["js_dynamic_motion"], result.text)

    def test_image_data_allocations_are_bounded(self):
        result = self.check_page("""
            const ctx = document.getElementById('canvas').getContext('2d');
            for (const allocate of [
                () => ctx.getImageData(0, 0, 2001, 2000),
                () => ctx.createImageData({width: 2000, height: 2001}),
                () => ctx.createImageData(1, Infinity),
            ]) {
                try {
                    allocate();
                    throw new Error('oversize allocation succeeded');
                } catch (error) {
                    if (!(error instanceof RangeError)) throw error;
                }
            }
            ctx.fillRect(0, 0, 1, 1);
        """, animated=False)
        self.assertTrue(result.ok, result.text)

    def test_size_overload_allocates_zeroed_independent_pixels(self):
        result = self.check_page("""
            const ctx = document.getElementById('canvas').getContext('2d');
            const img = ctx.createImageData(3, 2);
            img.data[0] = 50;
            const sized = ctx.createImageData(img);
            const sampled = ctx.getImageData(5, 6, -3, -2);
            for (const pixels of [sized, sampled]) {
                if (pixels.width !== 3 || pixels.height !== 2 || pixels.colorSpace !== 'srgb'
                    || !(pixels.data instanceof Uint8ClampedArray) || pixels.data.length !== 24
                    || pixels.data[0] !== 0 || pixels.data === img.data) {
                    throw new Error('bad independent pixel buffer');
                }
            }
            if (ctx.isPointInPath(1, 1) !== false || ctx.isPointInStroke(1, 1) !== false) {
                throw new Error('simulator should not invent hits');
            }
            ctx.putImageData(sized, 0, 0);
        """, animated=False)
        self.assertTrue(result.ok, result.text)
