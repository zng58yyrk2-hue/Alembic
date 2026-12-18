#!/usr/bin/env python3
"""Unified 4-Arm Paired Interleaved Benchmark Runner (Pre-Mortem Checklist A6).

Guarantees scientific attribution fairness:
1. Strict unsealed Dev dataset allowlist + single-read SHA-256 verification (A1).
2. Single continuous full-lifecycle atomic GPU lock via LMStudioCoordinator + IsolatedLlamaServer (A2).
3. Identical backend, KV cache type, prompt template, sampling parameters, and unified per-problem deadline
   across all arms:
     - native_xhigh        (pure baseline)
     - xhigh_plus_tools    (single-path + sandbox tools, unbiased cap)
     - xhigh_vote_matched  (budget-matched repeated native sampling + DeepConf weighted voting)
     - max_v4              (parallel reasoning architecture; max_v1/v2/v3 also supported)
4. Rotating interleaved order across (problem, seed) cells + mandatory thermal cooldown to cancel heat drift.
5. Strict separation of infrastructure failures (watchdog/network/timeout) vs model capability failures.
6. Paired difference statistics: McNemar discordant wins/losses + 95% bootstrap CIs for pass rate and wall time.
"""
from __future__ import annotations

import argparse
import datetime
from contextlib import ExitStack
import inspect
import math
import os
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.harness.graders import grade_response
from src.backend.dataset_loader import load_dev_dataset
from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator
from src.backend.watchdog import LiveResourceMonitor, SafetyWatchdog
from src.core.deepconf import DeepConfClient
from src.core.max_engine import Qwen4MaxEngine

PRESETS: Dict[str, List[str]] = {
    "tier4_smoke": [
        "v3_main_domino_parity",       # T1: clean zero-defect decoy audit (ZH)
        "v3_main_absorbing_walk",      # T2: exact fraction math (EN)
        "v3_main_lease_priority",      # T3: coupled state-machine coding (EN)
        "v3_main_textile_acceptance",  # T4: 16K multi-hop long doc (ZH)
    ],
    "smoke2": ["dev_math_06", "dev_code_04"],
    "hard6": ["dev_math_06", "dev_math_07", "dev_code_04", "dev_code_05", "dev_logic_03", "dev_deliv_03"],
}

DEFAULT_ARMS = ["native_xhigh", "xhigh_plus_tools", "xhigh_vote_matched", "max_v3"]
VALID_ARMS = ("native_xhigh", "native_high", "xhigh_plus_tools", "xhigh_vote_matched", "max_v1", "max_v2", "max_v3",
              "max_v4", "max_v5", "max_v6")


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def build_interleaved_schedule(
    problems: Sequence[Dict[str, Any]],
    seeds: Sequence[int],
    arms: Sequence[str],
) -> List[Tuple[Dict[str, Any], int, str, int]]:
    """Build thermal-debiased Latin-rotated interleaved schedule of (problem, seed, arm, slot_idx).

    Within each (problem, seed) cell, all arms run consecutively with rotated starting offset so every arm
    gets balanced cold/warm ordering across problems and seeds.
    """
    schedule: List[Tuple[Dict[str, Any], int, str, int]] = []
    n_arms = len(arms)
    slot = 0
    for s_idx, seed in enumerate(seeds):
        for p_idx, prob in enumerate(problems):
            offset = (p_idx + s_idx) % n_arms
            rotated_arms = list(arms[offset:]) + list(arms[:offset])
            for arm in rotated_arms:
                schedule.append((prob, seed, arm, slot))
                slot += 1
    return schedule


def load_done_keys(out_path: Path) -> Set[tuple]:
    done: Set[tuple] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            m = r.get("metrics") or {}
            done.add((
                r["id"],
                r["mode"],
                int(r["seed"]),
                m.get("kv_type"),
                m.get("ple"),
                m.get("max_tokens_cap"),
                m.get("budget_mode", "deployment"),
            ))
    return done


def paired_bootstrap_ci(diffs: Sequence[float], *, n_boot: int = 2000, seed: int = 12345) -> Tuple[float, float, float]:
    """Return (mean_diff, ci_low_95, ci_high_95) via deterministic paired bootstrap."""
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_v = sum(diffs) / n
    if n == 1:
        return mean_v, mean_v, mean_v
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return mean_v, lo, hi


def clustered_bootstrap_ci(
    clusters: Dict[str, List[float]], *, n_boot: int = 2000, seed: int = 12345
) -> Tuple[float, float, float]:
    """Cluster-resampled bootstrap CI over problem families so correlated multi-seed/same-family items
    do not masquerade as extra independent problems."""
    all_vals = [v for vals in clusters.values() for v in vals]
    if not all_vals:
        return 0.0, 0.0, 0.0
    mean_v = sum(all_vals) / len(all_vals)
    keys = sorted(clusters.keys())
    if len(keys) <= 1:
        return mean_v, mean_v, mean_v
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        cnt = 0
        for _ in range(len(keys)):
            cvals = clusters[keys[rng.randrange(len(keys))]]
            s += sum(cvals)
            cnt += len(cvals)
        means.append(s / max(cnt, 1))
    means.sort()
    return mean_v, means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]


def compute_paired_summary(records: Sequence[Dict[str, Any]], arms: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Compute per-arm summary + tier breakdown + clean-decoy FP rate + pool oracle gap +
    family-clustered paired comparisons.
    CRITICAL FAIRNESS RULE: `timed_out` counts as deterministic failure (NOT excluded!);
    ONLY true `infra_failed` (transport/watchdog/crash) is separated, alongside full-attempt delivery rate.
    """
    if arms is None:
        seen: List[str] = []
        for r in records:
            if r["mode"] not in seen:
                seen.append(r["mode"])
        arms = seen

    by_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    cell_map: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    for r in records:
        mode = r["mode"]
        if mode in by_arm:
            by_arm[mode].append(r)
        cell_map[(r["id"], int(r["seed"]), mode)] = r

    arm_stats: Dict[str, Dict[str, Any]] = {}
    for arm in arms:
        recs = by_arm[arm]
        infra_n = sum(1 for r in recs if bool((r.get("metrics") or {}).get("infra_failed")))
        timed_out_n = sum(1 for r in recs if bool((r.get("metrics") or {}).get("timed_out")))
        delivered_n = sum(
            1
            for r in recs
            if not bool((r.get("metrics") or {}).get("infra_failed"))
            and not bool((r.get("metrics") or {}).get("timed_out"))
            and bool((r.get("content_text") or "").strip())
        )
        valid = [r for r in recs if not bool((r.get("metrics") or {}).get("infra_failed"))]
        det = [r for r in valid if (r.get("grade") or {}).get("passed") is not None]
        passed = sum(1 for r in det if r["grade"]["passed"] is True)
        walls = [float((r.get("metrics") or {}).get("wall_s") or 0.0) for r in valid]
        toks = [int((r.get("metrics") or {}).get("completion_tokens") or 0) for r in valid]
        early_n = sum(1 for r in valid if (r.get("metrics") or {}).get("early_exit_reason"))

        # Clean-sample false-positive rate (separate metric!)
        decoys = [r for r in det if r.get("verifier") == "audit_clean_decoy"]
        decoy_fp = sum(1 for r in decoys if r["grade"]["passed"] is False)

        # Coding pool oracle vs final selection gap
        pool_recs = [r for r in valid if isinstance((r.get("metrics") or {}).get("pool_oracle"), dict)]
        pool_any = sum(1 for r in pool_recs if r["metrics"]["pool_oracle"].get("any_passed"))
        pool_final = sum(1 for r in pool_recs if (r.get("grade") or {}).get("passed") is True)

        # Per-tier pass rates
        tiers: Dict[str, Dict[str, Any]] = {}
        for r in det:
            t_label = str(r.get("tier") or "unassigned")
            entry = tiers.setdefault(t_label, {"passed": 0, "total": 0})
            entry["total"] += 1
            if r["grade"]["passed"] is True:
                entry["passed"] += 1

        arm_stats[arm] = {
            "total_runs": len(recs),
            "infra_failed": infra_n,
            "timed_out": timed_out_n,
            "delivery_rate": round(delivered_n / len(recs), 4) if recs else None,
            "det_valid": len(det),
            "det_passed": passed,
            "pass_rate": round(passed / len(det), 4) if det else None,
            "clean_decoy_fp_rate": round(decoy_fp / len(decoys), 4) if decoys else None,
            "clean_decoy_n": len(decoys),
            "pool_oracle_any": pool_any if pool_recs else None,
            "pool_final_passed": pool_final if pool_recs else None,
            "pool_n": len(pool_recs),
            "mean_wall_s": round(sum(walls) / len(walls), 2) if walls else None,
            "median_wall_s": round(statistics.median(walls), 2) if walls else None,
            "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "early_exits": early_n,
            "by_tier": tiers,
        }

    paired_diffs: List[Dict[str, Any]] = []
    all_cells = sorted({(r["id"], int(r["seed"])) for r in records})
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            a, b = arms[i], arms[j]
            pass_clusters: Dict[str, List[float]] = {}
            wall_clusters: Dict[str, List[float]] = {}
            b_only_win = 0
            a_only_win = 0
            both_pass = 0
            both_fail = 0
            n_det_pairs = 0
            n_wall_pairs = 0
            for pid, seed in all_cells:
                ra = cell_map.get((pid, seed, a))
                rb = cell_map.get((pid, seed, b))
                if not ra or not rb:
                    continue
                if (ra.get("metrics") or {}).get("infra_failed") or (rb.get("metrics") or {}).get("infra_failed"):
                    continue
                cluster_key = str(ra.get("family") or rb.get("family") or pid)
                wa = float((ra.get("metrics") or {}).get("wall_s") or 0.0)
                wb = float((rb.get("metrics") or {}).get("wall_s") or 0.0)
                wall_clusters.setdefault(cluster_key, []).append(wb - wa)
                n_wall_pairs += 1
                pa = (ra.get("grade") or {}).get("passed")
                pb = (rb.get("grade") or {}).get("passed")
                if pa is not None and pb is not None:
                    va = 1.0 if pa else 0.0
                    vb = 1.0 if pb else 0.0
                    pass_clusters.setdefault(cluster_key, []).append(vb - va)
                    n_det_pairs += 1
                    if vb > va:
                        b_only_win += 1
                    elif va > vb:
                        a_only_win += 1
                    elif va == 1.0:
                        both_pass += 1
                    else:
                        both_fail += 1

            pm, plo, phi = clustered_bootstrap_ci(pass_clusters)
            wm, wlo, whi = clustered_bootstrap_ci(wall_clusters)
            paired_diffs.append(
                {
                    "compare": f"{b} vs {a}",
                    "n_det_pairs": n_det_pairs,
                    "n_clusters": len(pass_clusters),
                    "n_wall_pairs": n_wall_pairs,
                    "b_only_wins": b_only_win,
                    "a_only_wins": a_only_win,
                    "both_pass": both_pass,
                    "both_fail": both_fail,
                    "pass_rate_delta": round(pm, 4) if n_det_pairs else None,
                    "pass_rate_ci95": [round(plo, 4), round(phi, 4)] if n_det_pairs else None,
                    "wall_s_delta": round(wm, 2) if n_wall_pairs else None,
                    "wall_s_ci95": [round(wlo, 2), round(whi, 2)] if n_wall_pairs else None,
                }
            )

    return {"arms": arm_stats, "paired": paired_diffs}


def print_paired_report(summary: Dict[str, Any], title: str) -> None:
    print(f"\n================ {title} ================", flush=True)
    for arm, st in summary["arms"].items():
        pr = f"{100.0 * st['pass_rate']:.1f}%" if st["pass_rate"] is not None else "N/A"
        dr = f"{100.0 * st['delivery_rate']:.1f}%" if st["delivery_rate"] is not None else "N/A"
        fp = f"{100.0 * st['clean_decoy_fp_rate']:.1f}%" if st["clean_decoy_fp_rate"] is not None else "N/A"
        pool_s = (
            f" | pool_oracle={st['pool_oracle_any']}/{st['pool_n']}->final={st['pool_final_passed']}/{st['pool_n']}"
            if st["pool_n"]
            else ""
        )
        print(
            f"  {arm:20s} | det={st['det_passed']}/{st['det_valid']} ({pr}) | deliv={dr} | "
            f"timeout={st['timed_out']} infra={st['infra_failed']} | decoy_FP={fp} | "
            f"mean_wall={st['mean_wall_s']}s med_wall={st['median_wall_s']}s tok={st['mean_tokens']}{pool_s}",
            flush=True,
        )
        if st.get("by_tier") and set(st["by_tier"].keys()) != {"unassigned"}:
            t_parts = [f"{k}:{v['passed']}/{v['total']}" for k, v in sorted(st["by_tier"].items())]
            print(f"    tiers -> {' | '.join(t_parts)}", flush=True)
    if summary["paired"]:
        print("\n--- Paired Differences (4 quadrants + family-clustered 95% CI, timeouts counted as fail) ---", flush=True)
        for p in summary["paired"]:
            pr_str = (
                f"{100.0 * p['pass_rate_delta']:+.1f}% (95% CI [{100.0 * p['pass_rate_ci95'][0]:+.1f}%, {100.0 * p['pass_rate_ci95'][1]:+.1f}%])"
                if p["pass_rate_delta"] is not None
                else "N/A"
            )
            w_str = (
                f"{p['wall_s_delta']:+.1f}s (95% CI [{p['wall_s_ci95'][0]:+.1f}s, {p['wall_s_ci95'][1]:+.1f}s])"
                if p["wall_s_delta"] is not None
                else "N/A"
            )
            print(
                f"  {p['compare']:36s} | pairs={p['n_det_pairs']} (B_win={p['b_only_wins']}, A_win={p['a_only_wins']}, "
                f"both_ok={p['both_pass']}, both_no={p['both_fail']}) | dPass={pr_str} | dWall={w_str}",
                flush=True,
            )


def _solve_with_engine(
    engine: Qwen4MaxEngine,
    prompt: str,
    *,
    mode: str,
    seed: int,
    deadline_s: float,
    max_tokens_cap: int,
    enforce_budget_on_max: bool,
    vote_k: int,
    cancel_event,
    max_workers_cap=4,
):
    """Call engine.solve forwarding unified kwargs cleanly."""
    sig = inspect.signature(engine.solve)
    kw: Dict[str, Any] = {"mode": mode, "seed": seed}
    if "deadline_s" in sig.parameters:
        kw["deadline_s"] = deadline_s
    if "max_tokens_cap" in sig.parameters:
        kw["max_tokens_cap"] = max_tokens_cap
    if "enforce_budget_on_max" in sig.parameters:
        kw["enforce_budget_on_max"] = enforce_budget_on_max
    if "max_workers_cap" in sig.parameters:
        kw["max_workers_cap"] = max_workers_cap
    if "vote_k" in sig.parameters:
        kw["vote_k"] = vote_k
    if "cancel_event" in sig.parameters:
        kw["cancel_event"] = cancel_event
    return engine.solve(prompt, **kw)


class RunWindow:
    def __init__(self, hours):
        self.end = time.monotonic() + hours*3600 if hours is not None else float("inf")

    def remaining(self):
        return max(0., self.end-time.monotonic())

    def is_set(self):
        return self.remaining() == 0


class AdaptiveSlots:
    """Policy decisions happen after an arm has drained, never during a generation."""
    def __init__(self, maximum):
        self.maximum = min(4,maximum)
        self.workers = self.maximum
        self.baselines = {}
        self.high = self.low = 0
        self.restarted = False
        self.swap_restarts_in_row = 0

    def observe(self, samples, speed, group):
        if not samples:
            return "hold"
        # Proactive swap/pressure recycle: whenever swap is elevated with tight RAM, OR free_pct<=12
        # with high compressed memory (prevents launching a 16K-23K long doc into an 11% free server!).
        if (samples[-1].swap_used_mib >= 1800.0 and samples[-1].free_pct <= 14) or (
            samples[-1].free_pct <= 12 and samples[-1].compressed_mib >= 4800.0
        ):
            self.high = self.low = 0
            if self.swap_restarts_in_row >= 2:
                return "stop"
            self.swap_restarts_in_row += 1
            return "restart"
        self.swap_restarts_in_row = 0
        def pressure(s):
            return (s.free_pct <= 12 or (s.swapout_mib_s or 0) >= 4 or
                    (s.free_pct < 18 and s.compressed_mib > 6144))
        rates = self.baselines.setdefault(group, [])
        slow = len(rates)>=3 and 0 < speed < .65*statistics.median(rates)
        stressed = (sum(pressure(s) for s in samples[-3:]) >= min(len(samples),2)
                    or (slow and samples[-1].free_pct<18))
        recovered = all(s.free_pct>=18 and (s.swapout_mib_s or 0)<.5 for s in samples[-3:]) and not slow
        if recovered and speed>0:
            rates.append(speed)
            del rates[:-9]
        self.high = self.high+1 if stressed else 0
        self.low = self.low+1 if recovered else 0
        if self.high>=2:
            self.high = self.low = 0
            if self.workers>2:
                self.workers=2
                return "downshift"
            if self.restarted:
                return "stop"
            self.restarted=True
            return "restart"
        if self.low>=3:
            self.restarted=False
            if self.workers<self.maximum:
                self.workers=self.maximum
                self.low=0
                return "upshift"
        return "hold"


def _open_session(stack, args, wd, coord):
    srv = stack.enter_context(IsolatedLlamaServer(
            ctx_size=args.ctx_size,
            parallel=args.parallel,
            kv_type=args.kv_type,
            no_mmproj=True,
            cpu_ple=True,
            lazy_mode="on",
            kv_unified=True,
            ctx_checkpoints=32,
            ple_path=Path(args.ple) if args.ple else None,
            log_path=ROOT / "eval/results/phase1_server_logs" / f"paired_4arm_{args.kv_type}.log",
            watchdog=wd,
            gpu_lock=coord.gpu_lock,
    ))
    mon = stack.enter_context(LiveResourceMonitor(wd, srv.proc.pid, interval_s=5.0))
    client = DeepConfClient(srv.base_url, srv.headers, global_abort=mon.abort_event)
    return srv, mon, Qwen4MaxEngine(client)


def main() -> None:
    ap = argparse.ArgumentParser(description="4-Arm Paired Interleaved Benchmark Runner (A6)")
    ap.add_argument("--dataset", default=None, help="Allowlisted Dev dataset ('dev_v1' | 'dev_v2' | exact path)")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default=None, help="Quick subset preset (smoke2 | hard6)")
    ap.add_argument("--ids", default=None, help="Comma-separated problem IDs (overrides --preset)")
    ap.add_argument("--arms", default=None, help="Comma-separated arms to run interleaved")
    ap.add_argument("--seeds", default="42", help="Comma-separated random seeds (e.g. 42,1042,2042)")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--cooldown-s", type=float, default=12.0, help="Mandatory cooldown seconds between runs")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--ctx-size", type=int, default=65536)
    ap.add_argument("--kv-type", default="q8_0", choices=["f16", "q8_0"])
    ap.add_argument("--ple", default=None, help="Optional engram-Q8_0 gguf_file path")
    ap.add_argument("--max-tokens-cap", type=int, default=16384, help="Uniform total token cap across arms")
    ap.add_argument(
        "--budget-mode",
        choices=["matched", "deployment"],
        default="matched",
        help="matched: enforce max_tokens_cap on all arms; deployment: no shared cap for Max modes",
    )
    ap.add_argument("--deadline-s", type=float, default=None, help="Uniform per-problem wall deadline (seconds)")
    ap.add_argument("--vote-k", type=int, default=3, help="Trajectory count for xhigh_vote_matched")
    ap.add_argument(
        "--no-pool-oracle",
        action="store_true",
        help="Disable post-hoc Dev candidate-pool oracle grading (generation vs selection gap diagnostic)",
    )
    ap.add_argument("--summarize-only", action="store_true", help="Only print paired summary from existing --out JSONL")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="Session duration. Unfinished arms are resumed at full per-question budget next night.")
    args = ap.parse_args()
    if args.max_hours is not None and (not math.isfinite(args.max_hours) or args.max_hours <= 0):
        ap.error("--max-hours must be positive and finite")
    if args.parallel < 1:
        ap.error("--parallel must be positive")
    smoke = args.preset == "tier4_smoke"
    if args.arms is None:
        args.arms = "max_v3" if smoke else ",".join(DEFAULT_ARMS)
    if args.deadline_s is None:
        args.deadline_s = 120. if smoke else 900.
    window = RunWindow(args.max_hours if args.max_hours is not None else (1/6 if smoke else None))
    if args.dataset is None:
        args.dataset = "dev_v3_main" if args.preset == "tier4_smoke" else "dev_v2"

    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"Invalid arm {a!r}; must be in {VALID_ARMS}")
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    out_path = Path(args.out)
    if args.summarize_only:
        if not out_path.exists():
            raise FileNotFoundError(f"JSONL not found: {out_path}")
        recs = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        summary = compute_paired_summary(recs, arms=arms)
        print_paired_report(summary, f"4-ARM PAIRED SUMMARY ({out_path.name})")
        return

    # A1: Allowlist + single-read SHA-256 verification before JSON parse
    ds_name, problems, ds_sha = load_dev_dataset(args.dataset, root=ROOT)
    print(f"Verified Dev dataset: {ds_name} (n={len(problems)}, sha256={ds_sha[:12]}...)", flush=True)

    wanted_ids: Optional[List[str]] = None
    if args.ids:
        wanted_ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    elif args.preset:
        wanted_ids = list(PRESETS[args.preset])
    if wanted_ids is not None:
        id_map = {p["id"]: p for p in problems}
        missing = [pid for pid in wanted_ids if pid not in id_map]
        if missing:
            raise ValueError(f"Requested problem IDs not in {ds_name}: {missing}")
        problems = [id_map[pid] for pid in wanted_ids]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ple_p = Path(args.ple) if args.ple else None
    ple_tag = str(ple_p.name) if ple_p else "default_iq4_nl"
    experiment = dict(dataset_sha256=ds_sha, arms=arms, seeds=seeds, deadline_s=args.deadline_s,
                      max_tokens_cap=args.max_tokens_cap, budget_mode=args.budget_mode, kv_type=args.kv_type,
                      parallel=args.parallel, ctx_size=args.ctx_size, ple=ple_tag, vote_k=args.vote_k,
                      no_pool_oracle=args.no_pool_oracle, git_head=git_head())
    if "xhigh_plus_tools" in arms:
        experiment["tools_audit_repro_protocol"] = 1
    if out_path.exists():
        exp_scientific = {k: v for k, v in experiment.items() if k != "git_head"}
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("experiment") is not None:
                    row_sci = {k: v for k, v in row["experiment"].items() if k != "git_head"}
                    if row_sci != exp_scientific:
                        raise ValueError("Resume configuration differs from the recorded experiment")
                if row.get("dataset_sha256") != ds_sha:
                    raise ValueError("Resume dataset hash differs")
    done_keys = load_done_keys(out_path)

    full_schedule = build_interleaved_schedule(problems, seeds, arms)
    todo = [
        item
        for item in full_schedule
        if (item[0]["id"], item[2], item[1], args.kv_type, ple_tag, args.max_tokens_cap, args.budget_mode) not in done_keys
    ]
    if not todo:
        print(f"All {len(full_schedule)} scheduled cells already exist in {out_path}.", flush=True)
        recs = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        print_paired_report(compute_paired_summary(recs, arms=arms), f"4-ARM PAIRED SUMMARY ({out_path.name})")
        return

    gh = git_head()
    print(
        f"Starting 4-arm paired interleaved eval: ds={ds_name} problems={len(problems)} seeds={seeds} "
        f"arms={arms} todo={len(todo)}/{len(full_schedule)} kv={args.kv_type} cap={args.max_tokens_cap} deadline={args.deadline_s}s",
        flush=True,
    )

    if window.is_set():
        return

    with LMStudioCoordinator() as coord:
        wd = SafetyWatchdog(min_free_pct=5, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)
        controller = AdaptiveSlots(args.parallel)
        with ExitStack() as stack:
            srv, mon, engine = _open_session(stack, args, wd, coord)
            restart_pending = False
            for run_idx, (prob, seed, arm, slot_idx) in enumerate(todo, 1):
                if window.is_set():
                    break
                if mon.abort_event.is_set():
                    raise RuntimeError(f"LIVE_WATCHDOG_ABORT: {mon.last_error}")
                restart_s = 0.0
                if restart_pending:
                    started = time.monotonic()
                    stack.close()
                    time.sleep(min(8.0, window.remaining()))
                    srv, mon, engine = _open_session(stack, args, wd, coord)
                    restart_s = time.monotonic()-started
                    coord.gpu_lock.log("adaptive_restart_verified", {"reload_health_s": restart_s})
                    restart_pending = False
                if window.is_set():
                    break
                pid = prob["id"]
                if mon.abort_event.is_set():
                    raise RuntimeError(f"LIVE_WATCHDOG_ABORT: {mon.last_error}")
                mon.drain_samples()
                before = wd.check(srv.proc.pid)
                mem_before = before.to_dict()
                workers = controller.workers
                print(
                    f"[{run_idx:02d}/{len(todo)}] slot={slot_idx} seed={seed} arm={arm} "
                    f"prob={pid} [{prob['category']}] (free%={mem_before['free_pct']})...",
                    flush=True,
                )
                try:
                    res = _solve_with_engine(
                        engine,
                        prob["prompt"],
                        mode=arm,
                        seed=seed,
                        deadline_s=args.deadline_s,
                        max_tokens_cap=args.max_tokens_cap,
                        enforce_budget_on_max=(args.budget_mode == "matched"),
                        vote_k=args.vote_k,
                        cancel_event=window,
                        max_workers_cap=workers,
                    )
                    if window.is_set() and res.abort_reason:
                        break  # Night boundary is not a failed attempt. Resume this arm next night.
                    content = res.content
                    metrics = res.to_metrics()
                    diag = dict(metrics.get("diagnostics") or {})
                    cand_codes = diag.pop("candidate_codes", None)
                    diag.pop("_best_fallback_content", None)
                    metrics["diagnostics"] = diag
                    metrics["kv_type"] = args.kv_type
                    metrics["ple"] = ple_tag
                    metrics["max_tokens_cap"] = args.max_tokens_cap
                    metrics["budget_mode"] = args.budget_mode
                    metrics["deadline_s"] = args.deadline_s
                    metrics["schedule_slot"] = slot_idx

                    # Post-hoc Dev pool oracle check (Generation Gap vs Selection Gap diagnostic; NEVER fed back to engine!)
                    if (not args.no_pool_oracle) and cand_codes and prob.get("verifier") == "python_unittest":
                        cand_passes = [
                            bool(grade_response(prob, f"```python\n{c}\n```").get("passed"))
                            for c in cand_codes
                        ]
                        metrics["pool_oracle"] = {
                            "branch_passes": dict(zip(diag.get("candidate_branch_ids", []), cand_passes)),
                            "pool_size": len(cand_codes),
                            "passed_count": sum(cand_passes),
                            "any_passed": any(cand_passes),
                        }

                    if getattr(res, "infra_failed", False):
                        metrics["infra_failed"] = True
                        metrics["timed_out"] = False
                        grade = {
                            "passed": None,
                            "score": None,
                            "reason": f"infra_failed: {getattr(res, 'infra_error', None) or getattr(res, 'abort_reason', 'unknown')}",
                            "extracted": None,
                        }
                    elif getattr(res, "timed_out", False):
                        metrics["infra_failed"] = False
                        metrics["timed_out"] = True
                        grade = {
                            "passed": False,
                            "score": 0.0,
                            "reason": "deadline_exceeded",
                            "extracted": None,
                        }
                    else:
                        metrics.setdefault("infra_failed", False)
                        metrics.setdefault("timed_out", False)
                        grade = grade_response(prob, content)
                except Exception as exc:
                    err_desc = f"{type(exc).__name__}: {exc}"
                    content = ""
                    metrics = {
                        "mode": arm,
                        "kv_type": args.kv_type,
                        "ple": ple_tag,
                        "max_tokens_cap": args.max_tokens_cap,
                        "budget_mode": args.budget_mode,
                        "deadline_s": args.deadline_s,
                        "schedule_slot": slot_idx,
                        "wall_s": 0.0,
                        "completion_tokens": 0,
                        "infra_failed": True,
                        "timed_out": False,
                        "infra_error": err_desc,
                    }
                    grade = {"passed": None, "score": None, "reason": f"infra_exception: {err_desc}", "extracted": None}

                # Save the verdict even if the post-run hard watchdog trips.
                after = None
                guard_error = None
                try:
                    after = wd.check(srv.proc.pid)
                except Exception as exc:
                    guard_error = exc
                samples = mon.drain_samples()
                if after:
                    samples.append(after)
                wall = metrics.get("wall_s") or 0
                speed = metrics.get("completion_tokens",0)/wall if wall > 0 else 0
                action = controller.observe(samples,speed,(arm,prob["category"])) if after else "stop"
                restart_pending = action == "restart"
                metrics.update(max_workers_cap=workers, next_workers_cap=controller.workers,
                               slot_action=action, effective_tokens_s=round(speed,3),
                               restart_health_s=round(restart_s,3))
                mem_after = after.to_dict() if after else dict(free_pct=None,swap_used_mib=None,error=str(guard_error))
                rec = {
                    "experiment": experiment,
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                    "git_head": gh,
                    "dataset": ds_name,
                    "dataset_sha256": ds_sha,
                    "mode": arm,
                    "id": pid,
                    "tier": prob.get("tier"),
                    "family": prob.get("family"),
                    "category": prob["category"],
                    "verifier": prob["verifier"],
                    "seed": seed,
                    "metrics": metrics,
                    "grade": grade,
                    "mem_before": mem_before,
                    "mem_after": mem_after,
                    "content_text": content,
                }
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                if guard_error:
                    raise guard_error
                if mon.abort_event.is_set():
                    raise RuntimeError(f"LIVE_WATCHDOG_ABORT: {mon.last_error}")
                if action == "stop":
                    print("Persistent pressure after verified restart; checkpoint saved.", flush=True)
                    break

                print(
                    f"  -> {pid} ({arm}, s={seed}): passed={grade['passed']} infra={metrics.get('infra_failed')} | "
                    f"wall={metrics.get('wall_s')}s tok={metrics.get('completion_tokens')} "
                    f"tools={metrics.get('tool_calls', 0)} early={metrics.get('early_exit_reason')} "
                    f"free%={mem_after['free_pct']} swap={mem_after['swap_used_mib']}M | {str(grade['reason'])[:85]}",
                    flush=True,
                )
                if run_idx < len(todo):
                    time.sleep(min(args.cooldown_s, window.remaining()))

    recs = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()] if out_path.exists() else []
    summary = compute_paired_summary(recs, arms=arms)
    print_paired_report(summary, f"4-ARM PAIRED SUMMARY ({out_path.name})")


if __name__ == "__main__":
    main()
