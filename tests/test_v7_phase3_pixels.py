"""Phase 3-2: PNG decoding and blank/static checks without a vision model."""
import struct
import sys
import time
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.verifiers import pixels as P  # noqa: E402


def _filter_row(ftype, row, prev, bpp):
    out = bytearray()
    for i, v in enumerate(row):
        a = row[i - bpp] if i >= bpp else 0
        b = prev[i]
        c = prev[i - bpp] if i >= bpp else 0
        pred = {0: 0, 1: a, 2: b, 3: (a + b) >> 1, 4: P._paeth(a, b, c)}[ftype]
        out.append((v - pred) & 0xFF)
    return bytes(out)


def encode_png(width, height, pixel, color=2):
    """pixel(x, y) -> (r, g, b); colour type 2 (RGB) or 6 (RGBA, opaque). Cycles through all 5 filters."""
    bpp = 3 if color == 2 else 4
    rows, prev, raw = [], bytes(width * bpp), bytearray()
    for y in range(height):
        row = bytearray()
        for x in range(width):
            row += bytes(pixel(x, y)) + (b"\xff" if color == 6 else b"")
        ftype = y % 5
        raw += bytes([ftype]) + _filter_row(ftype, row, prev, bpp)
        prev = bytes(row)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (P.PNG_SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b""))


def scene(square_x=None, size=40, w=200, h=150):
    def pixel(x, y):
        if square_x is not None and square_x <= x < square_x + size and 50 <= y < 50 + size:
            return (220, 30, 30)
        return (255, 255, 255)
    return encode_png(w, h, pixel)


class DecoderTests(unittest.TestCase):
    def test_all_filter_types_round_trip(self):
        for color in (2, 6):
            data = encode_png(37, 23, lambda x, y: ((x * 7) % 256, (y * 11) % 256, (x * y) % 256), color)
            frame = P.decode_png(data)
            self.assertEqual((frame.width, frame.height), (37, 23))
            for x, y in ((0, 0), (36, 22), (13, 9), (5, 20)):
                self.assertEqual(frame.pixel(x, y), ((x * 7) % 256, (y * 11) % 256, (x * y) % 256))

    def test_rejects_bad_or_hostile_input(self):
        with self.assertRaises(P.PNGError):
            P.decode_png(b"GIF89a")
        bomb = encode_png(1, 1, lambda x, y: (0, 0, 0)).replace(struct.pack(">II", 1, 1), struct.pack(">II", 9000, 9000))
        with self.assertRaises(P.PNGError):
            P.decode_png(bomb)

    def test_real_browser_screenshots(self):
        shots = sorted((ROOT / "tests/fixtures/screenshots").glob("*.png"))
        self.assertTrue(shots)
        t0 = time.monotonic()
        result = P.analyze_frames([shots[0].read_bytes()])
        self.assertLess(time.monotonic() - t0, 10)
        frame = result["frames"][0]
        self.assertEqual((frame["width"], frame["height"]), (960, 720))
        self.assertFalse(frame["blank"], "a real rendered page has content")


class VerdictTests(unittest.TestCase):
    def test_blank_page(self):
        result = P.analyze_frames([scene(), scene()], expect_motion=True)
        self.assertTrue(result["blank"])
        self.assertIn("every frame is (almost) blank", result["problems"])
        self.assertFalse(result["passed"])

    def test_small_changing_controls_cannot_pass_an_empty_scene(self):
        for base in ((5, 9, 13), (132, 176, 198)):
            def picture(offset):
                def pixel(x, y):
                    if (y > 82 and x < offset) or (44 < y < 49 and 60 < x < 70):
                        return (240, 240, 240)
                    return tuple(c + (x + y) % 9 for c in base)
                return encode_png(160, 100, pixel)
            result = P.analyze_frames([picture(60), picture(100)], expect_motion=True)
            self.assertFalse(result["blank"])
            self.assertFalse(result["static"])
            self.assertFalse(result["passed"])
            self.assertIn("main picture", result["problems"][0])

    def test_frozen_animation(self):
        result = P.analyze_frames([scene(20), scene(20), scene(20)], expect_motion=True)
        self.assertFalse(result["blank"])
        self.assertTrue(result["static"])
        self.assertIn("nothing visibly moves between frames", result["problems"])

    def test_moving_animation(self):
        result = P.analyze_frames([scene(20), scene(60), scene(100)], expect_motion=True)
        self.assertTrue(result["passed"], result["problems"])
        self.assertGreater(result["changes"][0]["changed_fraction"], 0.01)
        x0, y0, x1, y1 = result["changes"][0]["changed_box"]
        self.assertTrue(18 <= x0 <= 22 and 98 <= x1 <= 100 and 50 <= y0 and y1 < 90)

    def test_still_picture_is_fine_when_no_motion_expected(self):
        self.assertTrue(P.analyze_frames([scene(20), scene(20)], expect_motion=False)["passed"])

    def test_partly_blank_sequence_is_flagged(self):
        result = P.analyze_frames([scene(20), scene(), scene(60)], expect_motion=True)
        self.assertIn("some frames are (almost) blank", result["problems"])


if __name__ == "__main__":
    unittest.main()
