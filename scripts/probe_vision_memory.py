#!/usr/bin/env python3
"""Can a big-job gear keep the vision module loaded? (12-12, TODO 4-20 option B)

For each profile, start the real engine with vision on (mmproj from $QWEN4_MAX_RUNTIME_CONFIG, e.g. the F16 file),
fill one slot with a long prompt, review a page screenshot with the vision model while a second long prompt runs,
and record the lowest free memory and swap seen. The engine's own safety watchdog stays on; a safety stop is a result.

    QWEN4_MAX_RUNTIME_CONFIG=/path/cfg.json python3 -I scripts/probe_vision_memory.py --profiles turbo,balanced \
        --page eval/results/bench_20261212/artifacts/octopus_web --out eval/results/vision_mem_20261212
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness import web_vendor  # noqa: E402
from src.harness.visual import analyze_frames, browser_capturer, contact_sheet, review_sheet  # noqa: E402
from src.harness.workspace import Workspace  # noqa: E402
from src.server.runtime import RUNTIME_PROFILES, RuntimeSettings, lmstudio_launcher  # noqa: E402

REQUEST = ("生成基于 Three.js 的「章鱼骑自行车」3D 交互网页应用。它包含带有程序化动态触手与吸盘的 Q 弹章鱼、复古薄荷绿海滨巡航"
           "自行车、无限滚动的木栈道与蔚蓝海景，以及支持晴天/落日/夜骑切换和音效互动的极简毛玻璃中文界面。")


def memory() -> tuple:
    free = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().rsplit(":", 1)[-1]
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    used = float(swap.split("used = ")[1].split("M")[0]) if "used = " in swap else -1.0
    return int(free.strip().rstrip("%")), used


class Sampler(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.rows = []

    def run(self) -> None:
        t0 = time.monotonic()
        while not self.stop.is_set():
            free, swap = memory()
            self.rows.append((round(time.monotonic() - t0, 1), free, swap))
            self.stop.wait(1.0)


def long_prompt(tokens: int) -> str:
    text, files = [], sorted((ROOT / "src").rglob("*.py"))
    for f in files:
        text.append(f.read_text(encoding="utf-8"))
        if sum(map(len, text)) > tokens * 3.2:
            break
    return "".join(text)[:int(tokens * 3.2)]


def fill(llm, tokens: int, branch: str, out: dict) -> None:
    t = time.monotonic()
    tr = llm.generate_trajectory([{"role": "user", "content": long_prompt(tokens) + "\n\nReply with one word: done."}],
                                 branch_id=branch, reasoning_effort="low", max_tokens=48, reasoning_cap=16,
                                 answer_budget_on_force=16, logprobs=False, temperature=0.2)
    out[branch] = {"prompt_tokens": tr.prompt_tokens, "wall_s": round(time.monotonic() - t, 1),
                   "error": tr.infra_error or (tr.abort_reason if tr.aborted else None)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", default="turbo,balanced")
    ap.add_argument("--page", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cool-s", type=float, default=60.0)
    ap.add_argument("--no-vision", action="store_true", help="baseline: same load without the vision module")
    args = ap.parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    work = Path(tempfile.mkdtemp()) / "page"
    shutil.copytree(ROOT / args.page, work)
    ws = Workspace(work)
    html, missing = web_vendor.inline_local_scripts(ws, "index.html", ws.read_text("index.html"))
    capture = browser_capturer()(html, [0.5, 1.5, 3.0, 5.0])
    assert capture is not None and capture.frames and not missing, "capture failed"
    sheet = contact_sheet(capture.frames)
    (out_dir / "sheet.png").write_bytes(sheet)
    pixels = analyze_frames(capture.frames, expect_motion=True)

    results = {"pixels": pixels["problems"], "runs": []}
    for i, name in enumerate(p for p in args.profiles.split(",") if p):
        if i:
            time.sleep(args.cool_s)
        prof = dict(RUNTIME_PROFILES[name], vision=not args.no_vision)
        settings = RuntimeSettings(profile=name, warmup_slots=False, **prof)
        fill_tokens = int(prof["compact_at_tokens"] * 0.9)
        run = {"profile": name, "ctx_size": prof["ctx_size"], "parallel": prof["parallel"], "fill_tokens": fill_tokens}
        free0, swap0 = memory()
        run["before"] = {"free_pct": free0, "swap_mib": swap0}
        sampler = Sampler()
        sampler.start()
        t0 = time.monotonic()
        try:
            with lmstudio_launcher(settings, out_dir / f"logs_{name}") as started:
                run["startup_s"] = round(time.monotonic() - t0, 1)
                loads = {}
                fill(started.llm, fill_tokens, "fill_a", loads)
                second = threading.Thread(target=fill, args=(started.llm, fill_tokens, "fill_b", loads))
                second.start()
                t = time.monotonic()
                review = review_sheet(started.llm, REQUEST, sheet) if not args.no_vision else {"skipped": True}
                run["review_s"] = round(time.monotonic() - t, 1)
                run["review"] = review
                second.join()
                run["loads"] = loads
                run["safety_error"] = started.error()
        except Exception as exc:  # a safety stop is a result, not a crash of the probe
            run["error"] = f"{type(exc).__name__}: {exc}"[:600]
        finally:
            sampler.stop.set()
            sampler.join(3)
        rows = sampler.rows
        run["min_free_pct"] = min((r[1] for r in rows), default=None)
        run["max_swap_mib"] = max((r[2] for r in rows), default=None)
        run["samples"] = rows
        results["runs"].append(run)
        print(json.dumps({k: v for k, v in run.items() if k != "samples"}, ensure_ascii=False), flush=True)
    (out_dir / "result.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
