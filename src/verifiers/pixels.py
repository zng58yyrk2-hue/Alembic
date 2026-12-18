"""Objective picture checks without a vision model (Phase 3-2): is a frame blank, does anything move?

A small PNG decoder (standard library only: zlib) for the 8-bit, non-interlaced images browsers write, and
frame metrics built on it:
  content_fraction  share of pixels that differ clearly from the frame's dominant (background) colour
  changed_fraction  share of pixels that differ clearly between two frames, with the bounding box of change
Verdicts use fixed thresholds: a frame with under 0.3% content is "blank"; an animation whose consecutive
frames all change under 0.05% of pixels is "static". Pixels are compared on a stride grid (every 2nd pixel
in each direction by default) after full decoding, which keeps a 960x720 frame well under a second.
"""
from __future__ import annotations

import struct
import zlib
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_PIXELS = 4096 * 4096
TOLERANCE = 24  # per-channel difference that counts as "clearly different"
BLANK_BELOW = 0.003
STATIC_BELOW = 0.0005
SCENE_MIN_DETAIL = 0.03
DARK_CHANNEL_MAX = 32
_CHANNELS = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}


class PNGError(ValueError):
    pass


class Frame:
    __slots__ = ("width", "height", "rows")

    def __init__(self, width: int, height: int, rows: List[bytes]) -> None:
        self.width, self.height, self.rows = width, height, rows  # rows of RGB bytes

    def pixel(self, x: int, y: int) -> Tuple[int, int, int]:
        row = self.rows[y]
        return row[3 * x], row[3 * x + 1], row[3 * x + 2]


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def decode_png(data: bytes) -> Frame:
    if not data.startswith(PNG_SIGNATURE):
        raise PNGError("not a PNG")
    pos, idat, header, palette = 8, [], None, None
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        if len(chunk) != length:
            raise PNGError("truncated chunk")
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"PLTE":
            palette = chunk
        elif kind == b"IDAT":
            idat.append(chunk)
        elif kind == b"IEND":
            break
        pos += 12 + length
    if header is None:
        raise PNGError("missing IHDR")
    width, height, depth, color, _, _, interlace = header
    if depth != 8 or color not in _CHANNELS or interlace != 0:
        raise PNGError(f"unsupported PNG (depth {depth}, colour type {color}, interlace {interlace})")
    if not 0 < width * height <= MAX_PIXELS:
        raise PNGError("image too large")
    if color == 3 and not palette:
        raise PNGError("palette image without PLTE")
    bpp = _CHANNELS[color]
    stride = width * bpp
    raw = zlib.decompressobj().decompress(b"".join(idat), (stride + 1) * height + 1)
    if len(raw) < (stride + 1) * height:
        raise PNGError("image data too short")
    rows: List[bytes] = []
    prev = bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        ftype = raw[start]
        line = bytearray(raw[start + 1:start + 1 + stride])
        if ftype == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif ftype == 2:
            line = bytearray((a + b) & 0xFF for a, b in zip(line, prev))
        elif ftype == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                upper_left = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(left, prev[i], upper_left)) & 0xFF
        elif ftype != 0:
            raise PNGError(f"bad filter type {ftype}")
        prev = line
        rows.append(_to_rgb(bytes(line), color, palette))
    return Frame(width, height, rows)


def _to_rgb(line: bytes, color: int, palette: Optional[bytes]) -> bytes:
    if color == 2:
        return line
    if color == 6:  # composite on white so transparent areas read as page background
        out = bytearray()
        for i in range(0, len(line), 4):
            r, g, b, a = line[i:i + 4]
            out += bytes(((c * a + 255 * (255 - a)) // 255) for c in (r, g, b))
        return bytes(out)
    if color == 0:
        return bytes(v for g in line for v in (g, g, g))
    if color == 4:
        return bytes(v for i in range(0, len(line), 2)
                     for v in ((line[i] * line[i + 1] + 255 * (255 - line[i + 1])) // 255,) * 3)
    return bytes(v for idx in line for v in palette[3 * idx:3 * idx + 3])


def _differs(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> bool:
    return abs(a[0] - b[0]) > TOLERANCE or abs(a[1] - b[1]) > TOLERANCE or abs(a[2] - b[2]) > TOLERANCE


def scene_stats(frame: Frame) -> Dict[str, Any]:
    """Sample the inner 80% of the width and 20–75% of the height, away from typical controls.
    A channel-wise median tolerates noisy backgrounds better than the most frequent exact RGB triplet."""
    step = max(1, min(frame.width, frame.height) // 100)
    samples = [frame.pixel(x, y)
               for y in range(frame.height // 5, frame.height - frame.height // 4, step)
               for x in range(frame.width // 10, frame.width - frame.width // 10, step)]
    median = tuple(sorted(channel)[len(samples) // 2] for channel in zip(*samples))
    detail = sum(_differs(pixel, median) for pixel in samples) / len(samples)
    dark = sum(max(pixel) <= DARK_CHANNEL_MAX for pixel in samples) / len(samples)
    return {"detail_fraction": round(detail, 5), "dark_fraction": round(dark, 5),
            "too_dark": dark >= 1 - SCENE_MIN_DETAIL, "too_uniform": detail < SCENE_MIN_DETAIL}


def frame_stats(frame: Frame, step: int = 2) -> Dict[str, Any]:
    samples = [frame.pixel(x, y) for y in range(0, frame.height, step) for x in range(0, frame.width, step)]
    background = Counter(samples).most_common(1)[0][0]
    content = sum(1 for p in samples if _differs(p, background))
    fraction = content / len(samples)
    return {"width": frame.width, "height": frame.height, "background": "#%02x%02x%02x" % background,
            "content_fraction": round(fraction, 5), "blank": fraction < BLANK_BELOW, "scene": scene_stats(frame)}


def frame_change(a: Frame, b: Frame, step: int = 2) -> Dict[str, Any]:
    if (a.width, a.height) != (b.width, b.height):
        raise PNGError("frames differ in size")
    changed, total = 0, 0
    box = [a.width, a.height, -1, -1]
    for y in range(0, a.height, step):
        for x in range(0, a.width, step):
            total += 1
            if _differs(a.pixel(x, y), b.pixel(x, y)):
                changed += 1
                box = [min(box[0], x), min(box[1], y), max(box[2], x), max(box[3], y)]
    fraction = changed / total
    return {"changed_fraction": round(fraction, 5),
            "changed_box": None if changed == 0 else box}


def analyze_frames(pngs: List[bytes], *, expect_motion: bool = False) -> Dict[str, Any]:
    """Per-frame blankness and frame-to-frame motion, with plain verdicts a tool can report."""
    if not pngs:
        raise PNGError("no frames")
    frames = [decode_png(p) for p in pngs]
    stats = [frame_stats(f) for f in frames]
    changes = [frame_change(a, b) for a, b in zip(frames, frames[1:])]
    all_blank = all(s["blank"] for s in stats)
    static = bool(changes) and all(c["changed_fraction"] < STATIC_BELOW for c in changes)
    problems = []
    if all_blank:
        problems.append("every frame is (almost) blank")
    elif any(s["blank"] for s in stats):
        problems.append("some frames are (almost) blank")
    for i, frame in enumerate(stats, 1):
        scene = frame["scene"]
        if scene["too_dark"] or scene["too_uniform"]:
            appearance = "black" if scene["too_dark"] else "one colour"
            problems.append(f"Frame {i}: the main picture is almost entirely {appearance}. "
                            "Check scene visibility, opacity and drawing order; controls alone can still move.")
    if expect_motion and static:
        problems.append("nothing visibly moves between frames")
    if expect_motion and len(frames) < 2:
        problems.append("motion needs at least two frames")
    return {"frames": stats, "changes": changes, "blank": all_blank, "static": static, "problems": problems,
            "passed": not problems}


def encode_png(frame: Frame) -> bytes:
    """RGB, filter 0 per row; small and dependable rather than maximally compressed."""
    raw = b"".join(b"\x00" + row for row in frame.rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    header = struct.pack(">IIBBBBB", frame.width, frame.height, 8, 2, 0, 0, 0)
    return PNG_SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def contact_sheet(pngs: List[bytes], *, columns: int = 2, shrink: int = 2, gap: int = 8,
                  background: Tuple[int, int, int] = (128, 128, 128)) -> bytes:
    """Frames shrunk by an integer factor (nearest pixel) and laid out in a grid on a grey background, so one
    image shows the whole sequence to a reviewer (one image costs far fewer vision tokens than four)."""
    if not pngs or shrink < 1 or columns < 1:
        raise PNGError("need frames, shrink >= 1 and columns >= 1")
    frames = [decode_png(p) for p in pngs]
    w = max(f.width for f in frames) // shrink
    h = max(f.height for f in frames) // shrink
    rows_n = (len(frames) + columns - 1) // columns
    width, height = columns * w + (columns + 1) * gap, rows_n * h + (rows_n + 1) * gap
    if width * height > MAX_PIXELS:
        raise PNGError("contact sheet too large")
    canvas = [bytearray(bytes(background) * width) for _ in range(height)]
    for index, frame in enumerate(frames):
        ox = gap + (index % columns) * (w + gap)
        oy = gap + (index // columns) * (h + gap)
        for y in range(frame.height // shrink):
            src = frame.rows[y * shrink]
            line = bytearray()
            for x in range(frame.width // shrink):
                line += src[3 * x * shrink:3 * x * shrink + 3]
            canvas[oy + y][3 * ox:3 * ox + len(line)] = line
    return encode_png(Frame(width, height, [bytes(r) for r in canvas]))
