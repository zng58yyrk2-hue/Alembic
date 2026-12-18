#!/usr/bin/env python3
"""Controlled A/B benchmark of default IQ4_NL Engram vs standalone Q8_0 Engram (--ple).
Downloads engram-Q8_0 into isolated models/ dir (never touching ~/.lmstudio) and verifies official SHA-256."""
from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator
from src.backend.watchdog import SafetyWatchdog
from src.core.deepconf import DeepConfClient

ENGRAM_URL = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
ENGRAM_EXPECTED_SIZE = 21760487616
ENGRAM_EXPECTED_SHA256 = "0d6fdae2bf06db3dc0275cc307f147b2b4f74d0c1406f22713a6ee45ce4e31ec"
ENGRAM_PATH = ROOT / "models" / "Qwen4-35B-A3B-engram-Q8_0.gguf_file"

AB_PROBES = [
    ("zh_fact_reason", "请简要解释为什么热泵的制热系数（COP）可以大于 1，并给出卡诺热泵在室内 298K、室外 273K 时的理论最大 COP 精确分数。"),
    ("math_mod", "Compute the exact remainder when 13^2026 + 7^2026 is divided by 17. End with FINAL_ANSWER: <int>"),
    ("code_subtle", "In Python, explain concisely why `[[]]*3` differs from `[[] for _ in range(3)]` and write a 1-line safe deep-copy matrix initializer."),
    ("science_quant", "A satellite orbits Earth in a circular orbit of radius R. By what exact factor must its speed increase to escape Earth's gravity from that orbit?"),
    ("zh_logic", "甲、乙、丙三人中只有一人说真话。甲说：'乙在说谎。'乙说：'丙在说谎。'丙说：'甲和乙都在说谎。'请问谁说真话？"),
    ("en_long_synth", "List 5 distinct architectural differences between Gated DeltaNet linear attention and standard multi-head self-attention, focusing on memory complexity, state compression, and long-context recall trade-offs."),
]


def verify_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_engram_downloaded() -> Dict[str, Any]:
    ENGRAM_PATH.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    if not (ENGRAM_PATH.exists() and ENGRAM_PATH.stat().st_size == ENGRAM_EXPECTED_SIZE):
        print(f"Downloading Q8_0 Engram ({ENGRAM_EXPECTED_SIZE/1e9:.2f} GB) to {ENGRAM_PATH}...", flush=True)
        # Resume-capable curl download
        res = subprocess.run(
            ["curl", "-fL", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o", str(ENGRAM_PATH), ENGRAM_URL],
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"curl download failed with code {res.returncode}")
    dl_s = time.monotonic() - t0
    actual_size = ENGRAM_PATH.stat().st_size
    if actual_size != ENGRAM_EXPECTED_SIZE:
        raise RuntimeError(f"Size mismatch: got {actual_size}, expected {ENGRAM_EXPECTED_SIZE}")
    print("Verifying SHA-256 of engram-Q8_0 (21.76 GB)...", flush=True)
    t_h = time.monotonic()
    digest = verify_sha256(ENGRAM_PATH)
    hash_s = time.monotonic() - t_h
    if digest != ENGRAM_EXPECTED_SHA256:
        raise RuntimeError(f"SHA-256 mismatch! got {digest}, expected {ENGRAM_EXPECTED_SHA256}")
    print(f"SHA-256 VERIFIED OK in {hash_s:.1f}s: {digest}", flush=True)
    return {"download_s": round(dl_s, 1), "hash_s": round(hash_s, 1), "size": actual_size, "sha256": digest}


def run_arm(label: str, ple_path: Path | None, wd: SafetyWatchdog) -> Dict[str, Any]:
    print(f"\n--- Running Engram A/B arm: {label} (ple={ple_path}) ---", flush=True)
    t_load0 = time.monotonic()
    with IsolatedLlamaServer(
        ctx_size=32768,
        parallel=1,
        kv_type="q8_0",
        no_mmproj=True,
        cpu_ple=True,
        lazy_mode="on",
        ple_path=ple_path,
        log_path=ROOT / "eval/results/phase1_server_logs" / f"engram_ab_{label}.log",
        watchdog=wd,
    ) as srv:
        load_s = time.monotonic() - t_load0
        mem_idle = wd.check(srv.proc.pid).to_dict()
        client = DeepConfClient(srv.base_url, srv.headers)
        runs = []
        for idx, (pid, prompt) in enumerate(AB_PROBES):
            tr = client.generate_trajectory(
                [{"role": "user", "content": prompt}],
                branch_id=f"{label}_{pid}",
                reasoning_effort="low",
                temperature=0.0,
                seed=42,
                max_tokens=512,
                enable_loop_guard=False,
                cache_prompt=False,
            )
            mem_now = wd.check(srv.proc.pid).to_dict()
            tok_s = round(max(tr.total_gen_tokens - 1, 0) / max(tr.wall_s - tr.ttft_s, 1e-6), 2)
            runs.append({
                "id": pid,
                "wall_s": round(tr.wall_s, 2),
                "ttft_s": round(tr.ttft_s, 2),
                "tokens": tr.total_gen_tokens,
                "decode_tok_s": tok_s,
                "mean_chosen_lp": round(tr.mean_chosen_lp, 4),
                "mean_conf": round(tr.mean_conf, 3),
                "finish_reason": tr.finish_reason,
                "mem_free_pct": mem_now["free_pct"],
                "rss_gib": mem_now["server_rss_gib"],
                "swap_mib": mem_now["swap_used_mib"],
                "answer_preview": tr.content[:260],
            })
            print(f"  [{idx+1}/{len(AB_PROBES)}] {pid}: {tok_s} tok/s | lp={tr.mean_chosen_lp:.4f} | conf={tr.mean_conf:.2f} | rss={mem_now['server_rss_gib']} GiB free%={mem_now['free_pct']}", flush=True)
            time.sleep(2.0)

        warm_toks = [r["decode_tok_s"] for r in runs[1:]]
        return {
            "label": label,
            "ple_path": str(ple_path) if ple_path else None,
            "load_s": round(load_s, 2),
            "mem_idle": mem_idle,
            "cold_tok_s": runs[0]["decode_tok_s"],
            "warm_mean_tok_s": round(sum(warm_toks) / len(warm_toks), 2),
            "mean_chosen_lp": round(sum(r["mean_chosen_lp"] for r in runs) / len(runs), 4),
            "mean_conf": round(sum(r["mean_conf"] for r in runs) / len(runs), 3),
            "peak_rss_gib": max(r["rss_gib"] for r in runs if r["rss_gib"] is not None),
            "min_free_pct": min(r["mem_free_pct"] for r in runs if r["mem_free_pct"] is not None),
            "max_swap_mib": max(r["swap_mib"] for r in runs),
            "runs": runs,
        }


def main() -> None:
    dl_only = "--download-only" in sys.argv
    dl_info = ensure_engram_downloaded()
    if dl_only:
        print("Download & SHA-256 verification complete.")
        return

    report: Dict[str, Any] = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "download": dl_info,
    }
    with LMStudioCoordinator() as _:
        wd = SafetyWatchdog(min_free_pct=5, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)
        arm_iq4 = run_arm("iq4_nl_default", None, wd)
        time.sleep(10)
        arm_q8 = run_arm("q8_0_engram", ENGRAM_PATH, wd)
        report["iq4_nl"] = arm_iq4
        report["q8_0"] = arm_q8
        report["delta"] = {
            "warm_tok_s_diff": round(arm_q8["warm_mean_tok_s"] - arm_iq4["warm_mean_tok_s"], 2),
            "warm_tok_s_pct": round(100.0 * (arm_q8["warm_mean_tok_s"] - arm_iq4["warm_mean_tok_s"]) / max(arm_iq4["warm_mean_tok_s"], 1e-6), 1),
            "peak_rss_diff_gib": round(arm_q8["peak_rss_gib"] - arm_iq4["peak_rss_gib"], 3),
            "mean_chosen_lp_diff": round(arm_q8["mean_chosen_lp"] - arm_iq4["mean_chosen_lp"], 4),
            "mean_conf_diff": round(arm_q8["mean_conf"] - arm_iq4["mean_conf"], 3),
        }

    out = ROOT / "eval/results/phase2_engram_ab.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== ENGRAM A/B DELTA ===", json.dumps(report["delta"], indent=2), flush=True)


if __name__ == "__main__":
    main()
