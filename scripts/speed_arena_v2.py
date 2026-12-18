#!/usr/bin/env python3
"""Speed Arena v2 (Plan A + optional Plan B risky track):
Lossless speculative decoding showdown (plain vs ngram-mod vs builtin draft-mtp vs DFlash-2 Q8_0 vs combo),
M5 Metal tensor/NAX log diagnostics, 4-way concurrent throughput, 32K prefill + needle recall, and greedy parity.

Run tonight on AC power with external cooler (optionally after `sudo sysctl iogpu.wired_limit_mb=26624`):

    python3 -I scripts/speed_arena_v2.py
    python3 -I scripts/speed_arena_v2.py --include-risky
    python3 -I scripts/speed_arena_v2.py --arms plain,ngram_mod,draft_mtp_n2,draft_dflash2_n2,draft_dflash2_n3

Offline dry-run verification against FakeLlamaServer (no real model loaded):
    python3 -I scripts/speed_arena_v2.py --dry-run-url http://127.0.0.1:<port>
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.config import resolved_paths  # noqa: E402
from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator, spec_needs_draft_model  # noqa: E402
from src.backend.watchdog import (LiveResourceMonitor, SafetyWatchdog, capture_memory_snapshot,  # noqa: E402
                                  memory_stop_reason, standard_watchdog)


NEEDLE_CODE = "NEBULA-4927"

CODE_SOURCE = """class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.items = {}
        self.order = []

    def get(self, key):
        if key not in self.items:
            return None
        self.order.remove(key)
        self.order.append(key)
        return self.items[key]

    def put(self, key, value):
        if key in self.items:
            self.order.remove(key)
        elif len(self.order) >= self.capacity:
            oldest = self.order.pop(0)
            del self.items[oldest]
        self.items[key] = value
        self.order.append(key)
"""

PROMPTS: Dict[str, Dict[str, Any]] = {
    "code_edit": {
        "messages": [
            {"role": "system", "content": "You are a concise Python engineer. Output clean code and brief notes."},
            {"role": "user", "content": (
                "Refactor this LRUCache to use collections.OrderedDict with O(1) get/put, add optional TTL "
                "expiration (passing a monotonic clock function), a delete(key) method, and a stats() method "
                "returning hits, misses, evictions, and size. Output the complete updated module.\n\n"
                f"```python\n{CODE_SOURCE}```"
            )},
        ],
        "max_tokens": 512,
        "reasoning_effort": "off",
    },
    "math_reason": {
        "messages": [
            {"role": "system", "content": "Solve step by step concisely and end with FINAL: <number>."},
            {"role": "user", "content": (
                "How many integers between 1 and 1000 inclusive are divisible by 3 or 5, "
                "not divisible by 7, and have digit sum divisible by 2? Show exact reasoning and give FINAL."
            )},
        ],
        "max_tokens": 512,
        "reasoning_effort": "low",
    },
    "orig_prose": {
        "messages": [
            {"role": "system", "content": "You are a clear systems architecture writer."},
            {"role": "user", "content": (
                "Explain in 4 concise paragraphs why autoregressive LLM decoding is memory-bandwidth bound "
                "while prompt prefill is compute bound, and how block-diffusion speculative decoding shifts "
                "work from memory bandwidth onto idle matrix compute units."
            )},
        ],
        "max_tokens": 320,
        "reasoning_effort": "off",
    },
}


def build_32k_needle_prompt(target_chars: int = 115_000) -> Dict[str, Any]:
    """Build a deterministic ~32K-token cold prompt with a unique needle at 50% depth."""
    filler_unit = (
        "Section {i:04d} — Operational Ledger Archive: Routine telemetry verification confirmed nominal "
        "thermal envelope across rack cluster {c}, checksum group 0x{h:04x}, quarterly reconciliation "
        "completed without variance across staging and archive nodes.\n"
    )
    parts: List[str] = []
    total = 0
    idx = 1
    inserted = False
    half = target_chars // 2
    while total < target_chars:
        if not inserted and total >= half:
            needle = (
                f"\n[CRITICAL AUDIT RECORD #5000] The emergency release authorization code is {NEEDLE_CODE}. "
                "Record this exact token verbatim when asked.\n\n"
            )
            parts.append(needle)
            total += len(needle)
            inserted = True
        line = filler_unit.format(i=idx, c=(idx % 12) + 1, h=(idx * 2654435761) & 0xFFFF)
        parts.append(line)
        total += len(line)
        idx += 1
    doc = "".join(parts)
    return {
        "messages": [
            {"role": "system", "content": "Answer with the exact code requested and one short confirming sentence."},
            {"role": "user", "content": (
                f"Read the archive below carefully and report the emergency release authorization code.\n\n{doc}\n"
                "Question: What is the exact emergency release authorization code?"
            )},
        ],
        "max_tokens": 96,
        "reasoning_effort": "off",
    }


@dataclass
class ArenaArm:
    name: str
    track: str  # "safe" | "risky"
    spec_type: str = "none"
    draft_model_name: str = ""  # filename under models/ (empty uses resolved_paths()["draft_model_path"])
    spec_draft_n_max: Optional[int] = None
    spec_draft_p_min: Optional[float] = None
    kv_type: str = "q4_0"
    ctx_size: int = 196608
    parallel: int = 5
    cache_ram_mib: int = 1024
    checkpoints: int = 8
    checkpoint_min_step: int = 4096
    cache_idle_slots: bool = False
    prio: int = 2
    extra_args: List[str] = field(default_factory=list)
    note: str = ""


def _resolve_arm_draft(arm: ArenaArm, paths: Dict[str, Path]) -> Optional[Path]:
    if not spec_needs_draft_model(arm.spec_type):
        return None
    if arm.draft_model_name:
        return ROOT / "models" / arm.draft_model_name
    return paths["draft_model_path"]


def default_arms(*, include_risky: bool = False) -> List[ArenaArm]:
    safe = [
        ArenaArm("plain", "safe", spec_type="none", note="2.86.1 + --prio 2 + --no-cache-idle-slots baseline"),
        ArenaArm("ngram_mod", "safe", spec_type="ngram-mod", note="Old workbench default (ngram-mod)"),
        ArenaArm("draft_mtp_n2", "safe", spec_type="draft-mtp", spec_draft_n_max=2,
                 note="Zero-download built-in Qwen4 NextN MTP (n=2)"),
        ArenaArm("draft_dflash2_q4km_n2", "safe", spec_type="draft-dflash2",
                 draft_model_name="dflash2-Qwen4-35B-A3B-Q4_K_M.gguf", spec_draft_n_max=2,
                 note="DFlash-2 Q4_K_M (229 MiB, n=2 lossless MoE low-concurrency/parallel safe)"),
        ArenaArm("draft_dflash2_q4km_n3", "safe", spec_type="draft-dflash2",
                 draft_model_name="dflash2-Qwen4-35B-A3B-Q4_K_M.gguf", spec_draft_n_max=3,
                 note="DFlash-2 Q4_K_M (229 MiB, n=3 balanced lossless speed)"),
        ArenaArm("draft_dflash2_q4km_n5", "safe", spec_type="draft-dflash2",
                 draft_model_name="dflash2-Qwen4-35B-A3B-Q4_K_M.gguf", spec_draft_n_max=5,
                 note="DFlash-2 Q4_K_M (229 MiB, n=5 block-diffusion single-slot sweet spot)"),
        ArenaArm("draft_dflash2_n3", "safe", spec_type="draft-dflash2",
                 draft_model_name="dflash2-Qwen4-35B-A3B-Q8_0.gguf", spec_draft_n_max=3,
                 note="DFlash-2 Q8_0 (411 MiB, n=3 A/B comparison vs Q4_K_M)"),
        ArenaArm("kv_q8_196k_dflash2_q4km_n3", "safe", spec_type="draft-dflash2",
                 draft_model_name="dflash2-Qwen4-35B-A3B-Q4_K_M.gguf", spec_draft_n_max=3,
                 kv_type="q8_0", ctx_size=196608,
                 note="Q8_0 KV (196K ctx, +1.0 GB RAM, eliminates q4_0 dequant drag, higher long-ctx accuracy)"),
        ArenaArm("kv_f16_131k_dflash2_q4km_n3", "safe", spec_type="draft-dflash2",
                 draft_model_name="dflash2-Qwen4-35B-A3B-Q4_K_M.gguf", spec_draft_n_max=3,
                 kv_type="f16", ctx_size=131072,
                 note="F16 KV (131K ctx, +1.55 GB RAM, unlocks M5 NAX kernel_flash_attn_ext_tensor_f16_dk256_dv256)"),
        ArenaArm("kv_bf16_131k_dflash2_q4km_n3", "safe", spec_type="draft-dflash2",
                 draft_model_name="dflash2-Qwen4-35B-A3B-Q4_K_M.gguf", spec_draft_n_max=3,
                 kv_type="bf16", ctx_size=131072,
                 note="BF16 KV (131K ctx, +1.55 GB RAM, unlocks M5 NAX tensor FA with native Qwen4 dynamic range)"),
    ]
    if not include_risky:
        return safe
    risky = [
        ArenaArm("indexer_topk_1024_dflash2_q4km_n3", "risky", spec_type="draft-dflash2",
                 draft_model_name="dflash2-Qwen4-35B-A3B-Q4_K_M.gguf", spec_draft_n_max=3,
                 extra_args=["--override-kv", "qwen4exp.attention.indexer.top_k=int:1024"],
                 note="Sparse attention indexer top_k=1024 (default 2048); verify 32K needle recall"),
        ArenaArm("indexer_topk_512_dflash2_q4km_n3", "risky", spec_type="draft-dflash2",
                 draft_model_name="dflash2-Qwen4-35B-A3B-Q4_K_M.gguf", spec_draft_n_max=3,
                 extra_args=["--override-kv", "qwen4exp.attention.indexer.top_k=int:512"],
                 note="Sparse attention indexer top_k=512 (default 2048); verify 32K needle recall"),
    ]
    return safe + risky


def collect_host_diagnostics() -> Dict[str, Any]:
    """Read-only host power/GPU-limit/memory/model diagnostics."""
    diag: Dict[str, Any] = {"platform": sys.platform}
    try:
        out = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True, timeout=5).stdout.strip()
        diag["iogpu_wired_limit_mb"] = int(out) if out.isdigit() else out
    except Exception as exc:
        diag["iogpu_wired_limit_mb"] = f"error: {exc}"
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout.strip()
        diag["power_source"] = "AC" if "AC Power" in batt else ("Battery" if "Battery Power" in batt else batt[:80])
    except Exception:
        diag["power_source"] = "unknown"
    try:
        pm = subprocess.run(["pmset", "-g"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"lowpowermode\s+(\d+)", pm)
        diag["lowpowermode"] = int(m.group(1)) if m else None
    except Exception:
        diag["lowpowermode"] = None
    try:
        snap = capture_memory_snapshot()
        diag["free_pct"] = snap.free_pct
        diag["swap_used_mib"] = snap.swap_used_mib
    except Exception as exc:
        diag["memory_error"] = str(exc)
    paths = resolved_paths()
    draft = paths["draft_model_path"]
    diag["llama_server_bin"] = str(paths["llama_server_bin"])
    diag["draft_model_path"] = str(draft)
    diag["draft_model_exists"] = draft.exists()
    diag["draft_model_bytes"] = draft.stat().st_size if draft.exists() else 0
    return diag


_THERMAL_STATE_NAMES = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}


def read_thermal_snapshot() -> Dict[str, Any]:
    """Read zero-sudo macOS thermal state plus AppleSmartBattery VirtualTemperature / Temperature (°C)."""
    snap: Dict[str, Any] = {"thermal_state": None, "thermal_level": None, "virtual_temp_c": None, "batt_temp_c": None}
    try:
        objc_path = ctypes.util.find_library("objc")
        if objc_path:
            objc = ctypes.cdll.LoadLibrary(objc_path)
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.objc_msgSend.restype = ctypes.c_void_p
            objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            pi_cls = objc.objc_getClass(b"NSProcessInfo")
            pi = objc.objc_msgSend(pi_cls, objc.sel_registerName(b"processInfo"))
            objc.objc_msgSend.restype = ctypes.c_long
            level = int(objc.objc_msgSend(pi, objc.sel_registerName(b"thermalState")))
            snap["thermal_level"] = level
            snap["thermal_state"] = _THERMAL_STATE_NAMES.get(level, f"unknown({level})")
    except Exception:
        pass
    try:
        raw = subprocess.run(["ioreg", "-r", "-c", "AppleSmartBattery"], capture_output=True, text=True, timeout=5).stdout
        m_v = re.search(r'"VirtualTemperature"\s*=\s*(\d+)', raw)
        m_t = re.search(r'"Temperature"\s*=\s*(\d+)', raw)
        if m_v:
            snap["virtual_temp_c"] = round(int(m_v.group(1)) / 100.0, 2)
        if m_t:
            snap["batt_temp_c"] = round(int(m_t.group(1)) / 100.0, 2)
    except Exception:
        pass
    return snap


def wait_for_thermal_equilibrium(
    min_s: float,
    *,
    max_s: float = 600.0,
    target_temp_c: float = 0.0,
    poll_s: float = 15.0,
) -> Dict[str, Any]:
    """Wait at least ``min_s``, then optionally keep cooling until nominal thermal state and target VirtualTemperature."""
    t0 = time.monotonic()
    start_snap = read_thermal_snapshot()
    if min_s > 0:
        time.sleep(min_s)
    cur = read_thermal_snapshot()
    met = True
    if target_temp_c and target_temp_c > 0:
        limit = max(min_s, float(max_s))
        while True:
            vt = cur.get("virtual_temp_c")
            lvl = cur.get("thermal_level")
            temp_ok = vt is not None and vt <= target_temp_c
            state_ok = lvl == 0
            if temp_ok and state_ok:
                met = True
                break
            elapsed = time.monotonic() - t0
            if elapsed >= limit:
                met = False
                break
            rem = limit - elapsed
            print(
                f"  [thermal] waiting: virtual={vt}°C (target <={target_temp_c:.1f}°C), "
                f"state={cur.get('thermal_state')}, elapsed={elapsed:.0f}s/{limit:.0f}s",
                flush=True,
            )
            time.sleep(min(poll_s, rem))
            cur = read_thermal_snapshot()
    return {
        "waited_s": round(time.monotonic() - t0, 1),
        "met_target": met,
        "start": start_snap,
        "end": cur,
    }


def parse_server_log_diagnostics(log_path: Path) -> Dict[str, Any]:
    """Extract Metal tensor/NAX status, speculative init status, and draft acceptance lines from llama-server log."""
    info: Dict[str, Any] = {"has_tensor": None, "spec_lines": [], "warnings": []}
    if not log_path.exists():
        return info
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"has tensor\s*=\s*(true|false)", text, re.I)
    if m:
        info["has_tensor"] = m.group(1).lower() == "true"
    for line in text.splitlines():
        low = line.lower()
        if any(k in low for k in ("speculative", "draft", "mtp", "dflash", "has tensor", "has bfloat")):
            if len(info["spec_lines"]) < 30:
                info["spec_lines"].append(line.strip()[:220])
        if (" W " in line or " E " in line) and "unused tensor" not in low:
            if len(info["warnings"]) < 20:
                info["warnings"].append(line.strip()[:220])
    return info


def run_completion(
    base_url: str,
    headers: Dict[str, str],
    spec: Dict[str, Any],
    *,
    id_slot: Optional[int] = None,
    timeout_s: float = 300.0,
) -> Dict[str, Any]:
    effort = spec.get("reasoning_effort", "off")
    tpl_kwargs: Dict[str, Any] = {"reasoning_effort": effort}
    if effort == "off":
        tpl_kwargs["enable_thinking"] = False
    body: Dict[str, Any] = {
        "messages": spec["messages"],
        "max_tokens": spec["max_tokens"],
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": spec.get("cache_prompt", False),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": tpl_kwargs,
    }
    if spec.get("ignore_eos"):
        body["ignore_eos"] = True
    if spec.get("reasoning_budget_tokens") is not None:
        body["reasoning_budget_tokens"] = spec["reasoning_budget_tokens"]
    if id_slot is not None:
        body["id_slot"] = id_slot
    t0 = time.monotonic()
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
    )
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    finish_reason: Optional[str] = None
    ttft_s: Optional[float] = None
    first_content_s: Optional[float] = None
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            ctype = (r.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                for raw_line in r:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if not payload or payload == "[DONE]":
                        continue
                    obj = json.loads(payload)
                    if isinstance(obj.get("usage"), dict):
                        usage = obj["usage"]
                    if isinstance(obj.get("timings"), dict):
                        timings = obj["timings"]
                    choices = obj.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        delta = c0.get("delta") or {}
                        rc = delta.get("reasoning_content")
                        cc = delta.get("content")
                        if rc:
                            if ttft_s is None:
                                ttft_s = time.monotonic() - t0
                            reasoning_parts.append(str(rc))
                        if cc:
                            if ttft_s is None:
                                ttft_s = time.monotonic() - t0
                            if first_content_s is None:
                                first_content_s = time.monotonic() - t0
                            content_parts.append(str(cc))
                        if c0.get("finish_reason"):
                            finish_reason = c0["finish_reason"]
            else:
                data = json.load(r)
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content_parts.append(str(msg.get("content") or ""))
                reasoning_parts.append(str(msg.get("reasoning_content") or ""))
                finish_reason = choice.get("finish_reason")
                usage = data.get("usage") or {}
                timings = data.get("timings") or {}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "wall_s": round(time.monotonic() - t0, 3)}
    wall_s = time.monotonic() - t0
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    prompt_tokens = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    gen_tokens = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    gen_ms = float(timings.get("predicted_ms") or 0.0)
    prompt_tok_s = float(timings.get("prompt_per_second") or (prompt_tokens / (prompt_ms / 1000.0) if prompt_ms > 0 else 0.0))
    gen_tok_s = float(timings.get("predicted_per_second") or (gen_tokens / (gen_ms / 1000.0) if gen_ms > 0 else (gen_tokens / wall_s if wall_s > 0 else 0.0)))
    sha = hashlib.sha256((reasoning + "\n---\n" + content).encode("utf-8")).hexdigest()[:16]
    return {
        "ok": finish_reason is not None and gen_tokens > 0,
        "wall_s": round(wall_s, 3),
        "ttft_s": round(ttft_s if ttft_s is not None else wall_s, 3),
        "first_content_s": round(first_content_s, 3) if first_content_s is not None else None,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": timings.get("cache_n", (usage.get("prompt_tokens_details") or {}).get("cached_tokens")),
        "gen_tokens": gen_tokens,
        "prompt_tok_s": round(prompt_tok_s, 2),
        "gen_tok_s": round(gen_tok_s, 2),
        "draft_n": timings.get("draft_n"),
        "draft_accepted": timings.get("draft_n_accepted"),
        "finish_reason": finish_reason,
        "output_sha16": sha,
        "content": content,
        "reasoning": reasoning,
        "content_preview": content[:160],
        "needle_hit": (NEEDLE_CODE in content or NEEDLE_CODE in reasoning),
    }


def run_parallel_4x(base_url: str, headers: Dict[str, str], timeout_s: float = 300.0) -> Dict[str, Any]:
    """Send 4 concurrent decode requests across slots 0..3 and measure aggregate throughput."""
    jobs = [
        ("p0_code", PROMPTS["code_edit"], 0),
        ("p1_math", PROMPTS["math_reason"], 1),
        ("p2_prose", PROMPTS["orig_prose"], 2),
        ("p3_prose2", {
            "messages": [
                {"role": "system", "content": "You are a concise computer scientist."},
                {"role": "user", "content": "Write 3 short paragraphs comparing B-trees, LSM-trees, and hash indexes for NVMe SSDs."},
            ],
            "max_tokens": 320,
            "reasoning_effort": "off",
        }, 3),
    ]
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [(name, pool.submit(run_completion, base_url, headers, spec, id_slot=slot, timeout_s=timeout_s))
                for name, spec, slot in jobs]
        results = {name: fut.result() for name, fut in futs}
    wall_s = max(0.001, time.monotonic() - t0)
    ok_all = all(r.get("ok") for r in results.values())
    total_gen = sum(int(r.get("gen_tokens") or 0) for r in results.values())
    agg_tok_s = round(total_gen / wall_s, 2)
    return {
        "ok": ok_all,
        "wall_s": round(wall_s, 3),
        "total_gen_tokens": total_gen,
        "aggregate_tok_s": agg_tok_s,
        "per_slot": results,
    }


def run_arm_against_endpoint(
    arm: ArenaArm,
    base_url: str,
    headers: Dict[str, str],
    *,
    skip_32k: bool = False,
    needle_prompt: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"arm": asdict(arm), "workloads": {}}
    for key in ("code_edit", "math_reason", "orig_prose"):
        out["workloads"][key] = run_completion(base_url, headers, PROMPTS[key], id_slot=0)
    out["workloads"]["parallel_4x"] = run_parallel_4x(base_url, headers)
    if not skip_32k:
        prompt_32k = needle_prompt or build_32k_needle_prompt()
        out["workloads"]["long_32k_needle"] = run_completion(base_url, headers, prompt_32k, id_slot=0, timeout_s=420.0)
    return out


def render_markdown_summary(report: Dict[str, Any]) -> str:
    diag = report.get("diagnostics") or {}
    lines = [
        f"# Speed Arena v2 Report ({report.get('started')})",
        "",
        f"- Power: `{diag.get('power_source')}` | `lowpowermode={diag.get('lowpowermode')}` | `iogpu.wired_limit_mb={diag.get('iogpu_wired_limit_mb')}`",
        f"- Server binary: `{diag.get('llama_server_bin')}`",
        f"- Draft model: `{diag.get('draft_model_path')}` (exists={diag.get('draft_model_exists')})",
        "",
        "| Arm | Track | `has_tensor` | Code tok/s | Math tok/s | Prose tok/s | 4x Agg tok/s | 32K Prefill tok/s | 32K Needle | Greedy Parity vs Plain | Min Free% | Max Swap MiB/s | Temperature |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---|",
    ]
    arms = report.get("arms") or []
    plain = next((a for a in arms if (a.get("arm") or {}).get("name") == "plain"), None)
    plain_shas = {
        k: ((plain.get("workloads") or {}).get(k) or {}).get("output_sha16")
        for k in ("code_edit", "math_reason", "orig_prose")
    } if plain else {}

    for rec in arms:
        arm = rec.get("arm") or {}
        wl = rec.get("workloads") or {}
        err = rec.get("server_error")
        if err:
            lines.append(f"| `{arm.get('name')}` | {arm.get('track')} | ERR | — | — | — | — | — | — | {str(err)[:40]} | — | — | — |")
            continue
        code_tps = (wl.get("code_edit") or {}).get("gen_tok_s", "—")
        math_tps = (wl.get("math_reason") or {}).get("gen_tok_s", "—")
        prose_tps = (wl.get("orig_prose") or {}).get("gen_tok_s", "—")
        agg_tps = (wl.get("parallel_4x") or {}).get("aggregate_tok_s", "—")
        p32 = (wl.get("long_32k_needle") or {}).get("prompt_tok_s", "—")
        needle = "PASS" if (wl.get("long_32k_needle") or {}).get("needle_hit") else ("SKIP" if "long_32k_needle" not in wl else "MISS")
        if plain_shas and arm.get("name") != "plain":
            matches = sum(1 for k, sha in plain_shas.items() if sha and ((wl.get(k) or {}).get("output_sha16") == sha))
            parity = f"{matches}/{len(plain_shas)}"
        else:
            parity = "ref" if arm.get("name") == "plain" else "—"
        ht = (rec.get("log_diagnostics") or {}).get("has_tensor")
        ts = (rec.get("thermal_start") or {}).get("virtual_temp_c")
        te = (rec.get("thermal_end") or {}).get("virtual_temp_c")
        temp_str = f"{ts}->{te}°C" if (ts is not None and te is not None) else "—"
        lines.append(
            f"| `{arm.get('name')}` | {arm.get('track')} | {ht} | {code_tps} | {math_tps} | {prose_tps} | "
            f"{agg_tps} | {p32} | {needle} | {parity} | {rec.get('min_free_pct', '—')} | {rec.get('max_swapout_mib_s', '—')} | {temp_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include-risky", action="store_true", help="also run Plan B risky arms (F16 KV, indexer top_k)")
    ap.add_argument("--arms", default="", help="comma-separated subset of arm names to run")
    ap.add_argument("--skip-32k", action="store_true", help="skip the 32K cold prefill + needle workload")
    ap.add_argument("--cooldown-s", type=float, default=30.0, help="minimum thermal cooldown seconds between real-server arms")
    ap.add_argument("--target-temp-c", type=float, default=0.0, help="closed-loop VirtualTemperature ceiling (°C) before starting next arm (0=disabled)")
    ap.add_argument("--max-cooldown-s", type=float, default=600.0, help="maximum seconds to wait for --target-temp-c between arms")
    ap.add_argument("--recheck-plain", action="store_true", help="append a final plain_recheck arm to verify zero thermal drift")
    ap.add_argument("--out-dir", default="", help="output directory (default: eval/results/speed_arena_v2_<ts>)")
    ap.add_argument("--dry-run-url", default="", help="run offline against an already-running mock server URL (no real model)")
    args = ap.parse_args(argv)

    arms = default_arms(include_risky=args.include_risky or bool(args.arms))
    if args.arms:
        want = [x.strip() for x in args.arms.split(",") if x.strip()]
        by_name = {a.name: a for a in default_arms(include_risky=True)}
        missing = [w for w in want if w not in by_name]
        if missing:
            raise SystemExit(f"Unknown arm(s): {missing}. Available: {sorted(by_name)}")
        arms = [by_name[w] for w in want]
    if args.recheck_plain:
        arms.append(ArenaArm("plain_recheck", "safe", spec_type="none",
                             note="End-of-run plain baseline recheck for thermal-drift control"))

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "eval/results" / f"speed_arena_v2_{ts}")
    out_dir.mkdir(parents=True, exist_ok=True)
    diag = collect_host_diagnostics()
    report: Dict[str, Any] = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "diagnostics": diag,
        "arms": [],
    }
    stopped_for_cooldown = False
    needle_prompt = None if args.skip_32k else build_32k_needle_prompt(target_chars=4000 if args.dry_run_url else 115_000)

    if args.dry_run_url:
        headers = {"Content-Type": "application/json"}
        for arm in arms:
            rec = run_arm_against_endpoint(arm, args.dry_run_url, headers, skip_32k=args.skip_32k, needle_prompt=needle_prompt)
            rec["startup_s"] = 0.0
            rec["log_diagnostics"] = {"has_tensor": None, "spec_lines": [], "warnings": []}
            report["arms"].append(rec)
    else:
        if diag.get("power_source") == "Battery" or diag.get("lowpowermode") == 1:
            print("[WARNING] Running on Battery or Low Power Mode — results will be throttled!", flush=True)
        if diag.get("iogpu_wired_limit_mb") == 0:
            print("[TIP] iogpu.wired_limit_mb=0 (macOS default ~21-24 GB). For extra headroom run:\n"
                  "      sudo sysctl iogpu.wired_limit_mb=26624", flush=True)
        paths = resolved_paths()
        with LMStudioCoordinator() as coord:
            if args.target_temp_c and args.target_temp_c > 0:
                initial = wait_for_thermal_equilibrium(
                    0.0, max_s=args.max_cooldown_s, target_temp_c=args.target_temp_c
                )
                report["initial_cooldown"] = initial
                stopped_for_cooldown = not initial["met_target"]
            for idx, arm in enumerate(arms):
                if stopped_for_cooldown:
                    break
                thermal_start = read_thermal_snapshot()
                print(
                    f"\n=== [{idx + 1}/{len(arms)}] Running arm: {arm.name} ({arm.note}) "
                    f"[virtual={thermal_start.get('virtual_temp_c')}°C, state={thermal_start.get('thermal_state')}] ===",
                    flush=True,
                )
                draft_path = _resolve_arm_draft(arm, paths)
                if draft_path is not None and not draft_path.exists():
                    report["arms"].append({"arm": asdict(arm), "server_error": f"draft model missing: {draft_path}"})
                    continue
                log_path = out_dir / f"srv_{arm.name}.log"
                watchdog = standard_watchdog()
                t_start = time.monotonic()
                extra = list(arm.extra_args)
                if arm.cache_ram_mib >= 0:
                    extra.extend(["--cache-ram", str(arm.cache_ram_mib)])
                try:
                    with IsolatedLlamaServer(
                        ctx_size=arm.ctx_size, parallel=arm.parallel, kv_type=arm.kv_type,
                        vision_enabled=False, cpu_ple=True, lazy_mode="on", kv_unified=True,
                        ctx_checkpoints=arm.checkpoints,
                        checkpoint_min_step=arm.checkpoint_min_step,
                        cache_idle_slots=arm.cache_idle_slots,
                        spec_type=arm.spec_type,
                        spec_draft_model=draft_path,
                        spec_draft_ngl=99,
                        spec_draft_n_max=arm.spec_draft_n_max,
                        spec_draft_p_min=arm.spec_draft_p_min,
                        prio=arm.prio,
                        log_verbosity=4,
                        prevent_sleep=True,
                        extra_args=extra,
                        log_path=log_path,
                        watchdog=watchdog,
                        gpu_lock=coord.gpu_lock,
                    ) as srv:
                        startup_s = round(time.monotonic() - t_start, 2)
                        with LiveResourceMonitor(watchdog, srv.proc.pid, interval_s=2.0) as mon:
                            rec = run_arm_against_endpoint(
                                arm, srv.base_url, srv.headers, skip_32k=args.skip_32k, needle_prompt=needle_prompt
                            )
                            samples = mon.drain_samples()
                        rec["startup_s"] = startup_s
                        rec["min_free_pct"] = min((s.free_pct for s in samples if s.free_pct is not None), default=None)
                        rec["max_swapout_mib_s"] = round(
                            max((s.swapout_mib_s for s in samples if s.swapout_mib_s is not None), default=0.0), 2
                        )
                        rec["watchdog_abort"] = mon.abort_event.is_set()
                        rec["thermal_start"] = thermal_start
                        rec["thermal_end"] = read_thermal_snapshot()
                        rec["log_diagnostics"] = parse_server_log_diagnostics(log_path)
                        report["arms"].append(rec)
                except Exception as exc:
                    report["arms"].append({
                        "arm": asdict(arm),
                        "server_error": f"{type(exc).__name__}: {exc}",
                        "thermal_start": thermal_start,
                        "thermal_end": read_thermal_snapshot(),
                        "log_diagnostics": parse_server_log_diagnostics(log_path),
                    })
                (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
                (out_dir / "SUMMARY.md").write_text(render_markdown_summary(report), encoding="utf-8")
                if idx + 1 < len(arms) and (args.cooldown_s > 0 or args.target_temp_c > 0):
                    print(
                        f"Cooling down >= {args.cooldown_s:.0f}s"
                        + (f" and until virtual <={args.target_temp_c:.1f}°C (max {args.max_cooldown_s:.0f}s)" if args.target_temp_c > 0 else "")
                        + " before next arm...",
                        flush=True,
                    )
                    cd = wait_for_thermal_equilibrium(
                        args.cooldown_s, max_s=args.max_cooldown_s, target_temp_c=args.target_temp_c
                    )
                    report["arms"][-1]["cooldown_after"] = cd
                    stopped_for_cooldown = not cd["met_target"]
                    print(
                        f"  [thermal] cooled in {cd['waited_s']}s -> virtual={cd['end'].get('virtual_temp_c')}°C "
                        f"state={cd['end'].get('thermal_state')} met={cd['met_target']}",
                        flush=True,
                    )

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_md = render_markdown_summary(report)
    (out_dir / "SUMMARY.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md, flush=True)
    print(f"Saved: {out_dir / 'report.json'} and {out_dir / 'SUMMARY.md'}", flush=True)
    if stopped_for_cooldown:
        print("Cooling target not met. No additional arms started.", flush=True)
    return 2 if stopped_for_cooldown else 0


if __name__ == "__main__":
    raise SystemExit(main())
