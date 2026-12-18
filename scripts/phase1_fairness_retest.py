#!/usr/bin/env python3
"""Phase 1 Fairness Completion Suite (Rules #1, #3, #4, #5):
1. Runs native xhigh on the 6 new v2 Dev extension problems (math_06, math_07, zh_long_01..02, audit_repro_01, zh_logic_01).
2. Runs controlled F16 KV vs Q8_0 KV A/B on the two 10K-13K Chinese long-context tasks (zh_long_01, zh_long_02).
3. Runs 32K / 1800s + 3-seed (42, 1042, 2042) independent native xhigh retests on ALL failed or truncated
   deterministic Dev problems, computing exact pass@1 and pass@3.
4. Runs 32K / 1800s retest on truncated open-ended deliverables (dev_deliv_02, dev_deliv_03) and logs tail diagnostics.
Enforces SafetyWatchdog + 12s thermal cooldowns. NEVER touches sealed test files."""
from __future__ import annotations

import concurrent.futures
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.harness.graders import grade_response
from src.backend.server_manager import IsolatedLlamaServer
from src.backend.watchdog import SafetyWatchdog, capture_memory_snapshot
from src.core.deepconf import DeepConfClient, detect_thinking_loop
from src.verifiers.svg_runtime import render_html_screenshot
from src.core.max_engine import extract_code_block

DEV_V2 = ROOT / "eval/datasets/dev_v2.json"
V1_BASELINE = ROOT / "eval/results/dev_baseline_xhigh.jsonl"
V2_EXT_OUT = ROOT / "eval/results/dev_v2_ext_native_xhigh.jsonl"
KV_AB_OUT = ROOT / "eval/results/phase1_kv_longctx_ab.json"
RETEST_OUT = ROOT / "eval/results/dev_native_xhigh_32k_3seed.jsonl"
SCREENSHOT_DIR = ROOT / "eval/results/screenshots"


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_one_native(
    client: DeepConfClient,
    prob: dict,
    *,
    seed: int,
    max_tokens: int,
    timeout: float,
    kv_type: str,
    tag: str,
) -> dict:
    t0 = time.monotonic()
    try:
        tr = client.generate_trajectory(
            [{"role": "user", "content": prob["prompt"]}],
            branch_id=f"{tag}_s{seed}",
            reasoning_effort="xhigh",
            seed=seed,
            max_tokens=max_tokens,
            enable_loop_guard=False,
            cache_prompt=False,
            timeout=timeout,
        )
        content = tr.content
        loop_obs = detect_thinking_loop(tr.reasoning)
        grade = grade_response(prob, content)
        metrics = {
            "wall_s": round(time.monotonic() - t0, 2),
            "prompt_tokens": tr.prompt_tokens,
            "completion_tokens": tr.total_gen_tokens,
            "reasoning_tokens": tr.reasoning_tokens,
            "content_tokens": tr.content_tokens,
            "finish_reason": tr.finish_reason,
            "loop_detected_obs": loop_obs,
            "mean_conf": round(tr.mean_conf, 3),
            "min_group_conf_64": round(tr.min_group_conf_64, 3),
            "mean_chosen_lp": round(tr.mean_chosen_lp, 4),
            "kv_type": kv_type,
            "max_tokens": max_tokens,
            "reasoning_tail_400": tr.reasoning[-400:],
        }
    except Exception as exc:
        content = ""
        grade = {"passed": False, "score": 0.0, "reason": f"runtime_error: {exc}", "extracted": None}
        metrics = {"wall_s": round(time.monotonic() - t0, 2), "error": str(exc), "kv_type": kv_type, "max_tokens": max_tokens}

    screenshot = None
    if prob["verifier"] == "html_svg_validator" and content and grade.get("passed"):
        html = extract_code_block(content, "html") or content
        screenshot = render_html_screenshot(html, SCREENSHOT_DIR / f"{prob['id']}_native_xhigh_s{seed}.png")

    return {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "tag": tag,
        "id": prob["id"],
        "category": prob["category"],
        "verifier": prob["verifier"],
        "seed": seed,
        "metrics": metrics,
        "grade": grade,
        "screenshot": screenshot,
        "content_text": content,
    }


def main() -> None:
    problems = {p["id"]: p for p in json.loads(DEV_V2.read_text(encoding="utf-8"))}
    wd = SafetyWatchdog(min_free_pct=5, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)

    # ------------------------------------------------------------------
    # PART 1: Controlled F16 KV vs Q8_0 KV A/B on 10K-13K Chinese long-context tasks (Rule #4)
    # ------------------------------------------------------------------
    long_ids = ["dev_zh_long_01", "dev_zh_long_02"]
    if not KV_AB_OUT.exists():
        print("\n=== PART 1: F16 KV vs Q8_0 KV Long-Context A/B ===", flush=True)
        kv_report: Dict[str, Any] = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"), "arms": {}}
        for kv in ("f16", "q8_0"):
            arm_recs = []
            with IsolatedLlamaServer(
                ctx_size=32768, parallel=1, kv_type=kv, no_mmproj=True, cpu_ple=True, lazy_mode="on",
                log_path=ROOT / f"eval/results/phase1_server_logs/kv_ab_{kv}.log", watchdog=wd,
            ) as srv:
                client = DeepConfClient(srv.base_url, srv.headers)
                for pid in long_ids:
                    wd.check(srv.proc.pid)
                    rec = run_one_native(client, problems[pid], seed=42, max_tokens=12288, timeout=900.0, kv_type=kv, tag=f"kv_ab_{kv}")
                    rec["mem_after"] = capture_memory_snapshot(srv.proc.pid).to_dict()
                    arm_recs.append(rec)
                    print(
                        f"  [KV={kv}] {pid}: passed={rec['grade']['passed']} pt={rec['metrics'].get('prompt_tokens')} "
                        f"gen={rec['metrics'].get('completion_tokens')} wall={rec['metrics'].get('wall_s')}s "
                        f"free%={rec['mem_after']['free_pct']} | {rec['grade']['reason'][:80]}",
                        flush=True,
                    )
                    # Also save q8_0 run into v2 ext baseline if not already there
                    if kv == "f16":
                        if pid not in {r["id"] for r in load_jsonl(V2_EXT_OUT)}:
                            append_jsonl(V2_EXT_OUT, rec)
                    time.sleep(10.0)
            kv_report["arms"][kv] = arm_recs
            time.sleep(8.0)
        KV_AB_OUT.write_text(json.dumps(kv_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved KV A/B to {KV_AB_OUT}", flush=True)

    # ------------------------------------------------------------------
    # PART 2: Run remaining 4 new v2 Dev extensions on native xhigh (seed=42, max_tokens=16384)
    # ------------------------------------------------------------------
    ext_ids = ["dev_math_06", "dev_math_07", "dev_audit_repro_01", "dev_zh_logic_01"]
    done_ext = {r["id"] for r in load_jsonl(V2_EXT_OUT)}
    todo_ext = [pid for pid in ext_ids if pid not in done_ext]
    if todo_ext:
        print(f"\n=== PART 2: Native xhigh on new v2 Dev extensions ({todo_ext}) ===", flush=True)
        with IsolatedLlamaServer(
            ctx_size=40960, parallel=1, kv_type="q8_0", no_mmproj=True, cpu_ple=True, lazy_mode="on",
            log_path=ROOT / "eval/results/phase1_server_logs/v2_ext_native.log", watchdog=wd,
        ) as srv:
            client = DeepConfClient(srv.base_url, srv.headers)
            for pid in todo_ext:
                wd.check(srv.proc.pid)
                rec = run_one_native(client, problems[pid], seed=42, max_tokens=16384, timeout=900.0, kv_type="q8_0", tag="v2_ext_native")
                rec["mem_after"] = capture_memory_snapshot(srv.proc.pid).to_dict()
                append_jsonl(V2_EXT_OUT, rec)
                print(
                    f"  [v2_ext] {pid}: passed={rec['grade']['passed']} wall={rec['metrics'].get('wall_s')}s "
                    f"tok={rec['metrics'].get('completion_tokens')} fin={rec['metrics'].get('finish_reason')} | {rec['grade']['reason'][:85]}",
                    flush=True,
                )
                time.sleep(12.0)

    # ------------------------------------------------------------------
    # PART 3: Fair 32K + 3-Seed (pass@1 & pass@3) Retest on ALL failed/truncated Dev problems
    # ------------------------------------------------------------------
    all_base = {r["id"]: r for r in (load_jsonl(V1_BASELINE) + load_jsonl(V2_EXT_OUT))}
    # Identify deterministic failed/truncated problems + truncated open-ended deliverables
    det_retest_ids = []
    open_32k_ids = []
    for pid, r in all_base.items():
        fin = r["metrics"].get("finish_reason")
        passed = r["grade"].get("passed")
        if passed is False:
            if r["verifier"] == "rubric_blind":
                open_32k_ids.append(pid)
            else:
                det_retest_ids.append(pid)
        elif fin == "length" and r["verifier"] == "rubric_blind":
            open_32k_ids.append(pid)

    print(f"\n=== PART 3: Fair 32K + 3-Seed Retests ===", flush=True)
    print(f"  Deterministic 3-seed retests: {det_retest_ids}", flush=True)
    print(f"  Open-ended 32K retests:       {open_32k_ids}", flush=True)

    existing_retests = {(r["id"], r["seed"], r["metrics"].get("max_tokens")) for r in load_jsonl(RETEST_OUT)}

    # Use parallel=2, ctx=69632 (34.8K per slot!), kv=q8_0 so 2 independent seeds run concurrently at ~1.5x speed!
    with IsolatedLlamaServer(
        ctx_size=77824, parallel=2, kv_type="q8_0", no_mmproj=True, cpu_ple=True, lazy_mode="on", kv_unified=True,
        log_path=ROOT / "eval/results/phase1_server_logs/retest_32k_3seed.log", watchdog=wd,
    ) as srv:
        client = DeepConfClient(srv.base_url, srv.headers)

        # 3a. For every failed/truncated deterministic problem:
        # - If seed=42 was truncated (finish_reason == length), re-run seed=42 at max_tokens=32768!
        # - Always run seed=1042 and seed=2042 at max_tokens=32768 (in parallel pairs of 2!)
        for pid in det_retest_ids:
            base_r = all_base[pid]
            seeds_needed = []
            if base_r["metrics"].get("finish_reason") == "length" or base_r["metrics"].get("error"):
                seeds_needed.append(42)
            seeds_needed.extend([1042, 2042])
            seeds_todo = [s for s in seeds_needed if (pid, s, 32768) not in existing_retests]
            if not seeds_todo:
                continue
            # Run in chunks of 2 concurrently
            for i in range(0, len(seeds_todo), 2):
                chunk = seeds_todo[i : i + 2]
                wd.check(srv.proc.pid)
                print(f"  [32K/3-seed] {pid} seeds={chunk}...", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunk)) as ex:
                    futs = {
                        ex.submit(run_one_native, client, problems[pid], seed=s, max_tokens=32768, timeout=1800.0, kv_type="q8_0", tag="retest_32k"): s
                        for s in chunk
                    }
                    for fut in concurrent.futures.as_completed(futs):
                        rec = fut.result()
                        rec["mem_after"] = capture_memory_snapshot(srv.proc.pid).to_dict()
                        append_jsonl(RETEST_OUT, rec)
                        print(
                            f"    -> {pid} seed={rec['seed']}: passed={rec['grade']['passed']} wall={rec['metrics'].get('wall_s')}s "
                            f"tok={rec['metrics'].get('completion_tokens')} (t={rec['metrics'].get('reasoning_tokens')},a={rec['metrics'].get('content_tokens')}) "
                            f"fin={rec['metrics'].get('finish_reason')} loop={rec['metrics'].get('loop_detected_obs')} | {rec['grade']['reason'][:75]}",
                            flush=True,
                        )
                time.sleep(12.0)

        # 3b. Open-ended truncated problems (dev_deliv_02, dev_deliv_03): run seed=42 at 32K in parallel!
        open_todo = [pid for pid in open_32k_ids if (pid, 42, 32768) not in existing_retests]
        if open_todo:
            wd.check(srv.proc.pid)
            print(f"  [32K open-ended] {open_todo} seed=42...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, len(open_todo))) as ex:
                futs = {
                    ex.submit(run_one_native, client, problems[pid], seed=42, max_tokens=32768, timeout=1800.0, kv_type="q8_0", tag="retest_32k_open"): pid
                    for pid in open_todo
                }
                for fut in concurrent.futures.as_completed(futs):
                    rec = fut.result()
                    rec["mem_after"] = capture_memory_snapshot(srv.proc.pid).to_dict()
                    append_jsonl(RETEST_OUT, rec)
                    print(
                        f"    -> {rec['id']} seed=42: fin={rec['metrics'].get('finish_reason')} wall={rec['metrics'].get('wall_s')}s "
                        f"tok={rec['metrics'].get('completion_tokens')} (t={rec['metrics'].get('reasoning_tokens')},a={rec['metrics'].get('content_tokens')}) "
                        f"loop={rec['metrics'].get('loop_detected_obs')}",
                        flush=True,
                    )

    # Print consolidated pass@1 / pass@3 report
    retest_recs = load_jsonl(RETEST_OUT)
    print("\n=== FAIR NATIVE xhigh 32K + 3-SEED SUMMARY ===", flush=True)
    for pid in det_retest_ids:
        # Combine non-truncated seed=42 (if original wasn't truncated) + retest seeds
        runs_by_seed: Dict[int, dict] = {}
        if all_base[pid]["metrics"].get("finish_reason") != "length":
            runs_by_seed[42] = all_base[pid]
        for r in retest_recs:
            if r["id"] == pid:
                runs_by_seed[r["seed"]] = r
        seeds = sorted(runs_by_seed.keys())
        passes = [bool(runs_by_seed[s]["grade"]["passed"]) for s in seeds]
        p1 = sum(passes) / max(len(passes), 1)
        p3 = any(passes)
        print(f"  {pid:18s}: seeds={seeds} passes={passes} | pass@1={p1*100:5.1f}% | pass@3={p3}", flush=True)


if __name__ == "__main__":
    main()
