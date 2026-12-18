#!/usr/bin/env python3
"""Unified Phase 1 Patch & Phase 2 Attribution Runner.
Supports:
- Fair re-run of truncated/timed-out native xhigh tasks (32K / 1800s; auto-detects loop vs active derivation)
- Long-context F16 KV vs Q8_0 KV controlled verification
- 3-way Dev attribution evaluation: native_xhigh | xhigh_plus_tools | max_v1
- Canary 2-problem gate before full batch
Enforces SafetyWatchdog, 10-15s thermal cooldown, anti-double-load, and automatic LM Studio restore.
REFUSES to touch test_v1_sealed.json / test_v2_sealed.json."""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.harness.graders import grade_response
from src.backend.dataset_loader import load_dev_dataset
from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator
from src.backend.watchdog import LiveResourceMonitor, SafetyWatchdog, capture_memory_snapshot
from src.core.deepconf import DeepConfClient
from src.core.max_engine import Qwen4MaxEngine
from src.verifiers.svg_runtime import render_html_screenshot


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def load_done_keys(out_path: Path) -> Set[tuple]:
    done: Set[tuple] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                m = r.get("metrics") or {}
                done.add((r["id"], r["mode"], r["seed"], m.get("kv_type"), m.get("ple")))
    return done


def summarize_jsonl(path: Path, title: str) -> None:
    if not path.exists():
        return
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    det = [r for r in recs if r["grade"]["passed"] is not None]
    passed = sum(1 for r in det if r["grade"]["passed"])
    tot_wall = sum(r["metrics"].get("wall_s", 0.0) for r in recs)
    print(f"\n=== {title}: {passed}/{len(det)} deterministic passed ({100.0*passed/max(len(det),1):.1f}%) | total_wall={tot_wall/60:.1f}m ===", flush=True)
    by_cat: Dict[str, List[dict]] = {}
    for r in recs:
        by_cat.setdefault(r["category"], []).append(r)
    for cat, items in by_cat.items():
        di = [x for x in items if x["grade"]["passed"] is not None]
        pc = sum(1 for x in di if x["grade"]["passed"])
        aw = sum(x["metrics"].get("wall_s", 0.0) for x in items) / len(items)
        at = sum(x["metrics"].get("completion_tokens", 0) for x in items) / len(items)
        print(f"  {cat:22s}: {pc}/{len(di)} | avg_wall={aw:6.1f}s | avg_tok={at:7.0f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Allowlisted dev dataset key ('dev_v1' | 'dev_v2') or exact path")
    ap.add_argument(
        "--mode",
        choices=["native_xhigh", "xhigh_plus_tools", "xhigh_vote_matched", "max_v1", "max_v2"],
        required=True,
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", help="Comma-separated subset of problem IDs to run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cooldown-s", type=float, default=12.0)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--ctx-size", type=int, default=65536)
    ap.add_argument("--kv-type", default="q8_0", choices=["f16", "q8_0"])
    ap.add_argument("--ple", default=None, help="Optional path to engram-Q8_0 gguf_file")
    ap.add_argument("--max-tokens-native", type=int, default=16384, help="For native_xhigh mode only")
    ap.add_argument("--timeout-native", type=float, default=660.0, help="For native_xhigh mode only")
    ap.add_argument("--screenshot-dir", default=None)
    args = ap.parse_args()

    # A1: Strict fixed allowlist + single-read SHA-256 verification before JSON parse
    ds_name, problems, ds_sha = load_dev_dataset(args.dataset, root=ROOT)
    print(f"Verified Dev dataset: {ds_name} (n={len(problems)}, sha256={ds_sha[:12]}...)", flush=True)
    if args.ids:
        wanted = set(x.strip() for x in args.ids.split(",") if x.strip())
        problems = [p for p in problems if p["id"] in wanted]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ple_p = Path(args.ple) if args.ple else None
    ple_tag = str(ple_p.name) if ple_p else "default_iq4_nl"
    done_keys = load_done_keys(out_path)
    todo = [p for p in problems if (p["id"], args.mode, args.seed, args.kv_type, ple_tag) not in done_keys]
    if not todo:
        print(f"All {len(problems)} requested (id, mode, seed, kv, ple) tuples already in {out_path}.")
        summarize_jsonl(out_path, args.mode)
        return

    gh = git_head()
    print(f"Launching isolated server: mode={args.mode} parallel={args.parallel} ctx={args.ctx_size} kv={args.kv_type} ple={ple_p} todo={len(todo)}", flush=True)

    with LMStudioCoordinator() as coord:
        wd = SafetyWatchdog(min_free_pct=5, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)
        with IsolatedLlamaServer(
            ctx_size=args.ctx_size,
            parallel=args.parallel,
            kv_type=args.kv_type,
            no_mmproj=True,
            cpu_ple=True,
            lazy_mode="on",
            kv_unified=True,
            ctx_checkpoints=32,
            ple_path=ple_p,
            log_path=ROOT / "eval/results/phase1_server_logs" / f"runner_{args.mode}_{args.kv_type}.log",
            watchdog=wd,
            gpu_lock=coord.gpu_lock,
        ) as srv:
            with LiveResourceMonitor(wd, srv.proc.pid, interval_s=5.0) as mon:
                client = DeepConfClient(srv.base_url, srv.headers, global_abort=mon.abort_event)
                engine = Qwen4MaxEngine(client)

                for idx, prob in enumerate(todo, 1):
                    pid = prob["id"]
                    if mon.abort_event.is_set():
                        raise RuntimeError(f"LIVE_WATCHDOG_ABORT: {mon.last_error}")
                    wd.check(srv.proc.pid)
                    print(f"[{idx:02d}/{len(todo)}] ({args.mode}) Running {pid} [{prob['category']}]...", flush=True)
                    try:
                        if args.mode == "native_xhigh":
                            t0 = time.monotonic()
                            tr = client.generate_trajectory(
                                [{"role": "user", "content": prob["prompt"]}],
                                branch_id="native_xhigh",
                                reasoning_effort="xhigh",
                                seed=args.seed,
                                max_tokens=args.max_tokens_native,
                                enable_loop_guard=False,
                                cache_prompt=False,
                                timeout=args.timeout_native,
                            )
                            content = tr.content
                            metrics = {
                                "mode": "native_xhigh",
                                "kv_type": args.kv_type,
                                "ple": ple_tag,
                                "wall_s": round(time.monotonic() - t0, 2),
                                "completion_tokens": tr.total_gen_tokens,
                                "reasoning_tokens": tr.reasoning_tokens,
                                "content_tokens": tr.content_tokens,
                                "cached_tokens": tr.cached_tokens,
                                "finish_reason": tr.finish_reason,
                                "loop_detected_obs": tr.loop_detected,
                                "mean_conf": round(tr.mean_conf, 3),
                                "min_group_conf_64": round(tr.min_group_conf_64, 3),
                                "mean_chosen_lp": round(tr.mean_chosen_lp, 4),
                                "reasoning_tail_400": tr.reasoning[-400:],
                            }
                        else:
                            res = engine.solve(prob["prompt"], mode=args.mode, seed=args.seed)
                            content = res.content
                            metrics = res.to_metrics()
                            metrics["kv_type"] = args.kv_type
                            metrics["ple"] = ple_tag
                        grade = grade_response(prob, content)
                    except Exception as exc:
                        err_desc = f"{type(exc).__name__}: {exc}"
                        content = ""
                        metrics = {
                            "mode": args.mode,
                            "kv_type": args.kv_type,
                            "ple": ple_tag,
                            "wall_s": 0.0,
                            "completion_tokens": 0,
                            "infra_failed": True,
                            "infra_error": err_desc,
                            "error": err_desc,
                        }
                        grade = {"passed": False, "score": 0.0, "reason": f"infra_error: {err_desc}", "extracted": None}

                    screenshot_path = None
                    if args.screenshot_dir and prob["verifier"] == "html_svg_validator" and content:
                        from src.core.max_engine import extract_code_block
                        html = extract_code_block(content, "html") or content
                        sp = Path(args.screenshot_dir) / f"{pid}_{args.mode}.png"
                        screenshot_path = render_html_screenshot(html, sp)

                    mem = capture_memory_snapshot(srv.proc.pid).to_dict()
                    rec = {
                        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                        "git_head": gh,
                        "mode": args.mode,
                        "id": pid,
                        "category": prob["category"],
                        "verifier": prob["verifier"],
                        "seed": args.seed,
                        "metrics": metrics,
                        "grade": grade,
                        "mem_after": mem,
                        "screenshot": screenshot_path,
                        "content_text": content,
                    }
                    with open(out_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print(
                        f"  -> {pid}: passed={grade['passed']} score={grade['score']} | "
                        f"wall={metrics.get('wall_s')}s tok={metrics.get('completion_tokens')} "
                        f"tools={metrics.get('tool_calls', 0)} free%={mem['free_pct']} swap={mem['swap_used_mib']}M | {grade['reason'][:90]}",
                        flush=True,
                    )
                    if idx < len(todo):
                        time.sleep(args.cooldown_s)

    summarize_jsonl(out_path, f"{args.mode} ({args.kv_type})")


if __name__ == "__main__":
    main()
