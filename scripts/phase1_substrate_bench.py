#!/usr/bin/env python3
"""Phase 1 Substrate Verification: memory headroom, --parallel 4 throughput, thermal stability,
--reasoning-budget & streaming forced-</think> recovery, and DES (expert_used_count) gate."""
from __future__ import annotations

import concurrent.futures
import datetime
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator
from src.backend.watchdog import SafetyWatchdog, capture_memory_snapshot, find_qwen4_servers

RESULTS_DIR = ROOT / "eval" / "results"
LOG_DIR = ROOT / "eval" / "results" / "phase1_server_logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

HARD_PROMPT = (
    "Find the number of positive integers n <= 1000 such that n^2 + 3n + 5 is divisible by 11. "
    "Show clear modular arithmetic steps and give the exact final integer."
)

SVG_LOOP_PROMPT = (
    "Design a clean, self-contained animated SVG (viewBox 0 0 600 400) showing a mechanical "
    "orrery with the Sun, Earth, and Moon orbiting smoothly with CSS animations and crisp labels. "
    "Output only the complete valid <svg>...</svg> markup."
)

DES_PROMPTS = [
    "What is the remainder when 7^2026 is divided by 13? Answer concisely with the final integer.",
    "Write a Python function `min_window(s, t)` returning the shortest substring of s containing all characters of t in O(|s|+|t|) time.",
    "A fair 6-sided die is rolled repeatedly until a 6 appears. What is the expected number of rolls given that every roll before the 6 is even?",
]


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def stream_chat_with_logprobs(
    server: IsolatedLlamaServer,
    messages: List[Dict[str, Any]],
    *,
    reasoning_effort: str = "xhigh",
    max_tokens: int = 384,
    seed: int = 42,
    temperature: float = 1.0,
    top_logprobs: int = 20,
    abort_after_reasoning_tokens: Optional[int] = None,
    cache_prompt: bool = True,
    timeout: float = 240.0,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "messages": messages,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repeat_penalty": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "cache_prompt": cache_prompt,
    }
    req = urllib.request.Request(
        server.base_url + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=server.headers,
    )
    t0 = time.monotonic()
    first_tok_t: Optional[float] = None
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    token_confs: List[float] = []  # -mean(top-k logprobs) proxy per DeepConf
    token_lps: List[float] = []
    reasoning_tokens = 0
    content_tokens = 0
    finish_reason = None
    usage = None
    timings = None
    aborted_early = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            rc = delta.get("reasoning_content")
            cc = delta.get("content")
            if rc or cc:
                if first_tok_t is None:
                    first_tok_t = time.monotonic()
            if rc:
                reasoning_parts.append(rc)
                reasoning_tokens += 1
            if cc:
                content_parts.append(cc)
                content_tokens += 1
            lp_block = (ch.get("logprobs") or {}).get("content") or []
            for item in lp_block:
                lp = item.get("logprob")
                if lp is not None:
                    token_lps.append(float(lp))
                tops = item.get("top_logprobs") or []
                if tops:
                    # DeepConf confidence: C_i = -(1/k) * sum_{j=1..k} log P_i(j)
                    # Higher C_i = sharper / higher confidence? Wait: in DeepConf paper,
                    # C_i = -(1/k) sum log P_j; lower negative-log-prob => HIGHER confidence!
                    # Store negative mean logprob (smaller = more confident) and mean chosen logprob.
                    mean_neg_lp = -sum(float(t["logprob"]) for t in tops) / len(tops)
                    token_confs.append(mean_neg_lp)
            if abort_after_reasoning_tokens is not None and reasoning_tokens >= abort_after_reasoning_tokens and content_tokens == 0:
                aborted_early = True
                finish_reason = "client_reasoning_budget_abort"
                break

    elapsed = time.monotonic() - t0
    ttft = (first_tok_t - t0) if first_tok_t is not None else elapsed
    n_gen = (usage or {}).get("completion_tokens") or (reasoning_tokens + content_tokens)
    decode_t = max(elapsed - ttft, 1e-6)
    return {
        "elapsed_s": round(elapsed, 3),
        "ttft_s": round(ttft, 3),
        "n_gen": n_gen,
        "reasoning_tokens": reasoning_tokens,
        "content_tokens": content_tokens,
        "effective_tok_s": round(n_gen / max(elapsed, 1e-6), 2),
        "decode_tok_s": round(max(n_gen - 1, 0) / decode_t, 2) if n_gen > 1 else 0.0,
        "finish_reason": finish_reason,
        "aborted_early": aborted_early,
        "mean_chosen_logprob": round(sum(token_lps) / len(token_lps), 4) if token_lps else None,
        "mean_top20_neg_logprob": round(sum(token_confs) / len(token_confs), 4) if token_confs else None,
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        "timings": timings,
        "reasoning_text": "".join(reasoning_parts),
        "content_text": "".join(content_parts),
    }


def run_concurrent_batch(
    server: IsolatedLlamaServer,
    n_concurrent: int,
    max_tokens: int,
    prompt: str,
    seeds: List[int],
    reasoning_effort: str = "high",
) -> Dict[str, Any]:
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_concurrent) as ex:
        futs = [
            ex.submit(
                stream_chat_with_logprobs,
                server,
                [{"role": "user", "content": prompt}],
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
                seed=seeds[i],
                cache_prompt=True,
            )
            for i in range(n_concurrent)
        ]
        items = [f.result() for f in futs]
    wall_s = time.monotonic() - t0
    total_gen = sum(x["n_gen"] for x in items)
    return {
        "n_concurrent": n_concurrent,
        "max_tokens": max_tokens,
        "wall_s": round(wall_s, 3),
        "total_gen_tokens": total_gen,
        "aggregate_tok_s": round(total_gen / max(wall_s, 1e-6), 2),
        "mean_per_slot_tok_s": round(sum(x["effective_tok_s"] for x in items) / len(items), 2),
        "mean_ttft_s": round(sum(x["ttft_s"] for x in items) / len(items), 3),
        "cached_tokens_per_slot": [x["cached_tokens"] for x in items],
        "finish_reasons": [x["finish_reason"] for x in items],
        "mean_chosen_lps": [x["mean_chosen_logprob"] for x in items],
    }


def main() -> None:
    report: Dict[str, Any] = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_head": git_head(),
        "experiments": {},
    }

    # Snapshot before touching LM Studio
    existing = find_qwen4_servers()
    lms_pid = existing[0]["pid"] if existing else None
    report["lmstudio_loaded_snapshot"] = capture_memory_snapshot(lms_pid).to_dict()
    print("[0] LM Studio loaded snapshot:", report["lmstudio_loaded_snapshot"], flush=True)

    with LMStudioCoordinator() as _:
        unloaded_snap = capture_memory_snapshot().to_dict()
        report["unloaded_snapshot"] = unloaded_snap
        print("[0] Unloaded snapshot:", unloaded_snap, flush=True)

        wd = SafetyWatchdog(min_free_pct=5, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)

        # ---- Exp 1: Config A (--no-mmproj, F16 KV, parallel=1, ctx=50176) ----
        print("\n[1] Config A: --no-mmproj, F16 KV, parallel=1, ctx=50176", flush=True)
        with IsolatedLlamaServer(
            ctx_size=50176, parallel=1, kv_type="f16", no_mmproj=True, cpu_ple=False, lazy_mode="auto",
            log_path=LOG_DIR / "config_a.log", watchdog=wd,
        ) as srv:
            snap_idle = wd.check(srv.proc.pid).to_dict()
            r1 = stream_chat_with_logprobs(srv, [{"role": "user", "content": HARD_PROMPT}], reasoning_effort="xhigh", max_tokens=256, seed=42, cache_prompt=False)
            snap_after = wd.check(srv.proc.pid).to_dict()
            report["experiments"]["config_a_no_mmproj_f16_p1"] = {
                "mem_idle": snap_idle,
                "mem_after": snap_after,
                "run": {k: v for k, v in r1.items() if not k.endswith("_text")},
            }
            print("  Config A:", snap_after["server_rss_gib"], "GiB | free%", snap_after["free_pct"], "| tok/s:", r1["decode_tok_s"], flush=True)

        # ---- Exp 2: Config B (--no-mmproj, Q8_0 KV, parallel=1, ctx=50176, cpu_ple=True) ----
        print("\n[2] Config B: --no-mmproj, Q8_0 KV, parallel=1, ctx=50176, -ot PLE=CPU", flush=True)
        with IsolatedLlamaServer(
            ctx_size=50176, parallel=1, kv_type="q8_0", no_mmproj=True, cpu_ple=True, lazy_mode="on",
            log_path=LOG_DIR / "config_b.log", watchdog=wd,
        ) as srv:
            snap_idle = wd.check(srv.proc.pid).to_dict()
            r1 = stream_chat_with_logprobs(srv, [{"role": "user", "content": HARD_PROMPT}], reasoning_effort="xhigh", max_tokens=256, seed=42, cache_prompt=False)
            snap_after = wd.check(srv.proc.pid).to_dict()
            report["experiments"]["config_b_no_mmproj_q8kv_p1"] = {
                "mem_idle": snap_idle,
                "mem_after": snap_after,
                "run": {k: v for k, v in r1.items() if not k.endswith("_text")},
            }
            print("  Config B:", snap_after["server_rss_gib"], "GiB | free%", snap_after["free_pct"], "| tok/s:", r1["decode_tok_s"], flush=True)

        # ---- Exp 3: Config C (--no-mmproj, Q8_0 KV, parallel=4, ctx=65536, --kv-unified) ----
        print("\n[3] Config C: --no-mmproj, Q8_0 KV, parallel=4, ctx=65536, --kv-unified", flush=True)
        with IsolatedLlamaServer(
            ctx_size=65536, parallel=4, kv_type="q8_0", no_mmproj=True, cpu_ple=True, lazy_mode="on",
            kv_unified=True, ctx_checkpoints=32,
            log_path=LOG_DIR / "config_c_p4.log", watchdog=wd,
        ) as srv:
            snap_idle = wd.check(srv.proc.pid).to_dict()
            # Warmup prefix cache once (small 32 tokens)
            _ = stream_chat_with_logprobs(srv, [{"role": "user", "content": HARD_PROMPT}], reasoning_effort="high", max_tokens=32, seed=1, cache_prompt=True)
            b1 = run_concurrent_batch(srv, 1, 384, HARD_PROMPT, [101])
            snap_b1 = wd.check(srv.proc.pid).to_dict()
            time.sleep(3)
            b2 = run_concurrent_batch(srv, 2, 384, HARD_PROMPT, [201, 202])
            snap_b2 = wd.check(srv.proc.pid).to_dict()
            time.sleep(3)
            b4 = run_concurrent_batch(srv, 4, 384, HARD_PROMPT, [301, 302, 303, 304])
            snap_b4 = wd.check(srv.proc.pid).to_dict()

            # Sustained 3-round batch=4 thermal curve (4 x 512 = 2048 tok/round x 3 = 6144 tok)
            thermal_rounds = []
            for r_idx in range(3):
                tr = run_concurrent_batch(srv, 4, 512, HARD_PROMPT, [400 + r_idx * 10 + j for j in range(4)])
                sn = wd.check(srv.proc.pid).to_dict()
                tr["mem_after"] = sn
                thermal_rounds.append(tr)
                print(
                    f"  Thermal round {r_idx+1}/3: agg={tr['aggregate_tok_s']} tok/s | "
                    f"rss={sn['server_rss_gib']} GiB | free%={sn['free_pct']} | swap={sn['swap_used_mib']} MiB",
                    flush=True,
                )

            # Test 4b: Client-side stream abort + forced </think> continuation on SVG prompt
            print("  Testing client-side forced-</think> recovery on SVG prompt...", flush=True)
            part1 = stream_chat_with_logprobs(
                srv,
                [{"role": "user", "content": SVG_LOOP_PROMPT}],
                reasoning_effort="xhigh",
                max_tokens=1024,
                seed=77,
                abort_after_reasoning_tokens=200,
                cache_prompt=True,
            )
            # Continue via raw /completion or chat assistant prefill? Test chat_template /apply-template + /completion!
            tpl_res = srv.post_json(
                "/apply-template",
                {
                    "messages": [{"role": "user", "content": SVG_LOOP_PROMPT}],
                    "chat_template_kwargs": {"reasoning_effort": "xhigh"},
                },
            )
            base_prompt = tpl_res["prompt"]
            forced_prompt = (
                base_prompt
                + part1["reasoning_text"]
                + "\n[Thinking budget reached. Stop planning and output the final complete SVG now.]\n</think>\n"
            )
            t_cont = time.monotonic()
            cont_res = srv.post_json(
                "/completion",
                {
                    "prompt": forced_prompt,
                    "n_predict": 1024,
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "top_k": 20,
                    "seed": 77,
                    "cache_prompt": True,
                    "stop": ["<|im_end|>"],
                },
                timeout=180.0,
            )
            cont_dt = time.monotonic() - t_cont
            cont_text = cont_res.get("content", "")
            svg_valid = ("<svg" in cont_text) and ("</svg>" in cont_text)
            forced_recovery = {
                "part1_reasoning_tokens": part1["reasoning_tokens"],
                "part1_aborted": part1["aborted_early"],
                "cont_elapsed_s": round(cont_dt, 2),
                "cont_tokens": cont_res.get("tokens_predicted"),
                "cont_cached": cont_res.get("tokens_cached"),
                "has_complete_svg_tags": svg_valid,
                "cont_preview": cont_text[:240],
            }
            print("  Forced-</think> recovery:", {k: v for k, v in forced_recovery.items() if k != "cont_preview"}, flush=True)

            report["experiments"]["config_c_parallel4_q8kv"] = {
                "mem_idle": snap_idle,
                "batch_1": {**b1, "mem_after": snap_b1},
                "batch_2": {**b2, "mem_after": snap_b2},
                "batch_4": {**b4, "mem_after": snap_b4},
                "thermal_rounds": thermal_rounds,
                "forced_think_recovery": forced_recovery,
            }
            print(
                f"  Summary C: b1={b1['aggregate_tok_s']} | b2={b2['aggregate_tok_s']} | b4={b4['aggregate_tok_s']} tok/s "
                f"(speedup={b4['aggregate_tok_s']/max(b1['aggregate_tok_s'],1e-6):.2f}x)",
                flush=True,
            )

        # Cool down 10s before CLI reasoning-budget & DES gate
        time.sleep(10)

        # ---- Exp 4: CLI --reasoning-budget 192 test ----
        print("\n[4] CLI --reasoning-budget 192 test", flush=True)
        with IsolatedLlamaServer(
            ctx_size=32768, parallel=1, kv_type="q8_0", no_mmproj=True, cpu_ple=True, lazy_mode="on",
            extra_args=[
                "--reasoning-budget", "192",
                "--reasoning-budget-message", "Thinking budget reached. Provide the final answer now.",
            ],
            log_path=LOG_DIR / "config_d_budget.log", watchdog=wd,
        ) as srv:
            rb = stream_chat_with_logprobs(
                srv,
                [{"role": "user", "content": SVG_LOOP_PROMPT}],
                reasoning_effort="xhigh",
                max_tokens=1024,
                seed=77,
                cache_prompt=False,
            )
            report["experiments"]["config_d_cli_reasoning_budget"] = {
                "reasoning_tokens": rb["reasoning_tokens"],
                "content_tokens": rb["content_tokens"],
                "finish_reason": rb["finish_reason"],
                "has_complete_svg_tags": ("<svg" in rb["content_text"]) and ("</svg>" in rb["content_text"]),
                "content_preview": rb["content_text"][:200],
            }
            print("  CLI --reasoning-budget 192:", {k: v for k, v in report["experiments"]["config_d_cli_reasoning_budget"].items() if k != "content_preview"}, flush=True)

        # ---- Exp 5: Quick DES Gate (expert_used_count = 8 vs 10 vs 6) ----
        print("\n[5] Quick DES Gate: expert_used_count in [8, 10, 6]", flush=True)
        des_results = {}
        for k_exp in [8, 10, 6]:
            extra = [] if k_exp == 8 else ["--override-kv", f"qwen4exp.expert_used_count=int:{k_exp}"]
            try:
                with IsolatedLlamaServer(
                    ctx_size=16384, parallel=1, kv_type="q8_0", no_mmproj=True, cpu_ple=True, lazy_mode="on",
                    extra_args=extra,
                    log_path=LOG_DIR / f"des_k{k_exp}.log", watchdog=wd,
                ) as srv:
                    runs = []
                    for idx, p in enumerate(DES_PROMPTS):
                        res = stream_chat_with_logprobs(
                            srv,
                            [{"role": "user", "content": p}],
                            reasoning_effort="low",
                            max_tokens=512,
                            seed=42,
                            temperature=0.0,
                            cache_prompt=False,
                        )
                        runs.append({
                            "prompt_idx": idx,
                            "decode_tok_s": res["decode_tok_s"],
                            "n_gen": res["n_gen"],
                            "finish_reason": res["finish_reason"],
                            "mean_chosen_logprob": res["mean_chosen_logprob"],
                            "content_tail": res["content_text"][-220:],
                        })
                    des_results[f"k={k_exp}"] = {
                        "mean_decode_tok_s": round(sum(r["decode_tok_s"] for r in runs) / len(runs), 2),
                        "mean_chosen_lp": round(sum(r["mean_chosen_logprob"] for r in runs if r["mean_chosen_logprob"] is not None) / len(runs), 4),
                        "mem_after": wd.check(srv.proc.pid).to_dict(),
                        "runs": runs,
                    }
                    print(f"  DES k={k_exp}: tok/s={des_results[f'k={k_exp}']['mean_decode_tok_s']} | lp={des_results[f'k={k_exp}']['mean_chosen_lp']}", flush=True)
            except Exception as exc:
                des_results[f"k={k_exp}"] = {"error": str(exc)}
                print(f"  DES k={k_exp} FAILED: {exc}", flush=True)
        report["experiments"]["des_expert_count_gate"] = des_results

    # Verify LM Studio restored cleanly
    time.sleep(2)
    restored = find_qwen4_servers()
    report["restored_lmstudio_servers"] = len(restored)
    report["restored_snapshot"] = capture_memory_snapshot(restored[0]["pid"] if restored else None).to_dict()

    out_path = RESULTS_DIR / "phase1_substrate_bench.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nDONE! Saved full results to {out_path}", flush=True)
    print("Restored LM Studio servers:", len(restored), flush=True)


if __name__ == "__main__":
    main()
