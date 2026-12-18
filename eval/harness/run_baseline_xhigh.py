#!/usr/bin/env python3
"""Fair Native Qwen4-35B-A3B xhigh baseline runner on frozen Dev Set.
Checkpoints after every problem, enforces hardware SafetyWatchdog, and logs full telemetry."""
from __future__ import annotations

import argparse
import datetime
import json
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval.harness.graders import grade_response
from src.backend.dataset_loader import load_dev_dataset
from src.backend.watchdog import SafetyWatchdog, capture_memory_snapshot, find_qwen4_servers


def get_running_lmstudio_server() -> Dict[str, Any]:
    servers = find_qwen4_servers(include_raw_command=True)
    if len(servers) != 1:
        raise RuntimeError(f"Expected exactly 1 running Qwen4 llama-server, found {len(servers)}")
    srv = servers[0]
    parts = shlex.split(srv["command"])
    port = parts[parts.index("--port") + 1]
    key = parts[parts.index("--api-key") + 1]
    return {
        "pid": srv["pid"],
        "base_url": f"http://127.0.0.1:{port}",
        "headers": {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        "command": srv["command"],
    }


def detect_thinking_loop(text: str) -> bool:
    """Observational detector for degenerate repetitive micro-loops in reasoning text."""
    if len(text) < 1200:
        return False
    tail = text[-1200:]
    # Check if any 40-char substring repeats >= 4 times in the last 1200 chars
    for i in range(0, len(tail) - 40, 20):
        chunk = tail[i : i + 40]
        if chunk.strip() and tail.count(chunk) >= 4:
            return True
    return False


def query_native_xhigh(
    srv: Dict[str, Any],
    prompt: str,
    *,
    max_tokens: int = 16384,
    seed: int = 42,
    timeout: float = 660.0,
) -> Dict[str, Any]:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"reasoning_effort": "xhigh"},
        "temperature": 1.0,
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
        "top_logprobs": 20,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        srv["base_url"] + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=srv["headers"],
    )
    t0 = time.monotonic()
    first_t: Optional[float] = None
    r_parts: List[str] = []
    c_parts: List[str] = []
    r_toks = 0
    c_toks = 0
    chosen_lps: List[float] = []
    # Sliding window (size 64) DeepConf confidence (-mean top20 logprob; higher = more confident, lower = worse trough)
    win_buf: List[float] = []
    win_sum = 0.0
    min_group_conf_64 = float("inf")
    finish_reason = None
    usage = None
    timings = None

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
            if (rc or cc) and first_t is None:
                first_t = time.monotonic()
            if rc:
                r_parts.append(rc)
                r_toks += 1
            if cc:
                c_parts.append(cc)
                c_toks += 1
            lp_list = (ch.get("logprobs") or {}).get("content") or []
            for item in lp_list:
                lp = item.get("logprob")
                if lp is not None:
                    chosen_lps.append(float(lp))
                tops = item.get("top_logprobs") or []
                if tops:
                    c_i = -sum(float(t["logprob"]) for t in tops) / len(tops)
                    win_buf.append(c_i)
                    win_sum += c_i
                    if len(win_buf) > 64:
                        win_sum -= win_buf.pop(0)
                    if len(win_buf) == 64:
                        avg = win_sum / 64.0
                        if avg < min_group_conf_64:
                            min_group_conf_64 = avg

    elapsed = time.monotonic() - t0
    ttft = (first_t - t0) if first_t is not None else elapsed
    n_gen = (usage or {}).get("completion_tokens") or (r_toks + c_toks)
    reasoning_text = "".join(r_parts)
    content_text = "".join(c_parts)
    return {
        "wall_s": round(elapsed, 2),
        "ttft_s": round(ttft, 2),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": n_gen,
        "reasoning_tokens": r_toks,
        "content_tokens": c_toks,
        "decode_tok_s": round(max(n_gen - 1, 0) / max(elapsed - ttft, 1e-6), 2),
        "finish_reason": finish_reason,
        "mean_chosen_lp": round(sum(chosen_lps) / len(chosen_lps), 4) if chosen_lps else None,
        "min_group_conf_64": round(min_group_conf_64, 4) if min_group_conf_64 < float("inf") else None,
        "loop_detected_obs": detect_thinking_loop(reasoning_text),
        "timings": timings,
        "reasoning_text": reasoning_text,
        "content_text": content_text,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "eval/datasets/dev_v1.json"))
    ap.add_argument("--out", default=str(ROOT / "eval/results/dev_baseline_xhigh.jsonl"))
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--cooldown-s", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds_name, problems, ds_sha = load_dev_dataset(args.dataset, root=ROOT)
    print(f"Verified Dev dataset: {ds_name} (n={len(problems)}, sha256={ds_sha[:12]}...)", flush=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: Set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["id"])

    srv = get_running_lmstudio_server()
    wd = SafetyWatchdog(min_free_pct=5, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)
    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()

    print(f"Starting Native xhigh Dev baseline ({len(problems)} total, {len(done_ids)} already done) | git={git_head}", flush=True)

    for idx, prob in enumerate(problems, 1):
        pid = prob["id"]
        if pid in done_ids:
            continue
        wd.check(srv["pid"])
        print(f"[{idx:02d}/{len(problems)}] Running {pid} ({prob['category']})...", flush=True)
        try:
            res = query_native_xhigh(srv, prob["prompt"], max_tokens=args.max_tokens, seed=args.seed)
            grade = grade_response(prob, res["content_text"])
        except Exception as exc:
            err_desc = f"{type(exc).__name__}: {exc}"
            res = {"error": err_desc, "infra_failed": True, "wall_s": 0.0, "completion_tokens": 0, "reasoning_tokens": 0, "content_tokens": 0, "finish_reason": "error", "content_text": "", "reasoning_text": ""}
            grade = {"passed": False, "score": 0.0, "reason": f"infra_error: {err_desc}", "extracted": None}
        mem = capture_memory_snapshot(srv["pid"]).to_dict()
        rec = {
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "git_head": git_head,
            "mode": "native_xhigh",
            "id": pid,
            "category": prob["category"],
            "verifier": prob["verifier"],
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "metrics": {k: v for k, v in res.items() if k not in ("reasoning_text", "content_text", "timings")},
            "grade": grade,
            "mem_after": mem,
            "content_text": res.get("content_text", ""),
            "reasoning_char_len": len(res.get("reasoning_text", "")),
            "reasoning_tail_400": res.get("reasoning_text", "")[-400:],
        }
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(
            f"  -> {pid}: passed={grade['passed']} score={grade['score']} | "
            f"wall={rec['metrics'].get('wall_s')}s tok={rec['metrics'].get('completion_tokens')} "
            f"(think={rec['metrics'].get('reasoning_tokens')}, ans={rec['metrics'].get('content_tokens')}) "
            f"tok/s={rec['metrics'].get('decode_tok_s')} fin={rec['metrics'].get('finish_reason')} "
            f"free%={mem['free_pct']} | {grade['reason'][:90]}",
            flush=True,
        )
        if idx < len(problems):
            time.sleep(args.cooldown_s)

    # Print summary
    records = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    det = [r for r in records if r["grade"]["passed"] is not None]
    passed = sum(1 for r in det if r["grade"]["passed"])
    print(f"\n=== NATIVE xhigh DEV SUMMARY: {passed}/{len(det)} deterministic passed ({100.0*passed/max(len(det),1):.1f}%) ===", flush=True)
    by_cat: Dict[str, List[dict]] = {}
    for r in records:
        by_cat.setdefault(r["category"], []).append(r)
    for cat, items in by_cat.items():
        d_items = [x for x in items if x["grade"]["passed"] is not None]
        p_cnt = sum(1 for x in d_items if x["grade"]["passed"])
        avg_t = sum(x["metrics"].get("wall_s", 0) for x in items) / len(items)
        avg_tok = sum(x["metrics"].get("completion_tokens", 0) for x in items) / len(items)
        print(f"  {cat:22s}: {p_cnt}/{len(d_items)} det passed | avg_wall={avg_t:.1f}s | avg_tok={avg_tok:.0f}", flush=True)


if __name__ == "__main__":
    main()
