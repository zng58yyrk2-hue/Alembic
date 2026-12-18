#!/usr/bin/env python3
"""Can one request turn the Turbo draft model off, and is thinking faster without it?

12-12 octopus run in Turbo: the 229 MiB draft guessed right only 29-36% of the time while the model was thinking
(31 tok/s) but 64% while writing code (40 tok/s). Balanced (no draft model) runs ~37 tok/s. If a per-request
"speculative.n_max": 0 really disables the draft and thinking gets faster, the harness can think without the draft
and write code with it.

Run only when nothing else uses the model (release it in the workbench first):
    python3 scripts/probe_draft_toggle.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import template_kwargs  # noqa: E402
from src.server.runtime import RUNTIME_PROFILES, RuntimeSettings, lmstudio_launcher  # noqa: E402
from scripts.speed_arena_v2 import read_thermal_snapshot, wait_for_thermal_equilibrium  # noqa: E402

THINK = ("Think it through step by step before answering: design the data structures and animation math for a "
         "procedural octopus with 8 tentacles riding a bicycle in Three.js. Answer in 3 sentences.")
CODE = "Write a complete 120-line JavaScript module of 2D value-noise and easing helpers. Output only code."
CASES = [("think_draft", THINK, "xhigh", None), ("think_nodraft", THINK, "xhigh", 0),
         ("code_draft", CODE, "off", None), ("code_nodraft", CODE, "off", 0)]


def run(base, headers, prompt, effort, n_max):
    body = {"messages": [{"role": "user", "content": prompt}], "chat_template_kwargs": template_kwargs(effort),
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 11, "max_tokens": 2500, "stream": False,
            "cache_prompt": False, "id_slot": 0}
    if effort != "off":
        body["reasoning_budget_tokens"] = 2000
    if n_max is not None:
        body["speculative.n_max"] = n_max
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers=dict(headers, **{"Content-Type": "application/json"}))
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as resp:
        out = json.load(resp)
    timings = out.get("timings") or {}
    return {"wall_s": round(time.monotonic() - t0, 1), "gen_tokens": (out.get("usage") or {}).get("completion_tokens"),
            "tok_s": round(timings.get("predicted_per_second") or 0, 1),
            "draft_n": timings.get("draft_n"), "draft_accepted": timings.get("draft_n_accepted")}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cooldown-seconds", type=int, default=0,
                    help="minimum idle time before each sample, extended until the machine cools")
    args = ap.parse_args()
    if args.cooldown_seconds < 0:
        ap.error("--cooldown-seconds must be nonnegative")
    baseline = read_thermal_snapshot()
    target = (baseline["virtual_temp_c"] + 1.0) if baseline["virtual_temp_c"] is not None else 0.0
    settings = RuntimeSettings()
    for key, val in RUNTIME_PROFILES["turbo"].items():
        setattr(settings, key, val)
    settings.profile = "turbo"
    out_dir = ROOT / "eval" / "results" / f"draft_toggle_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True)
    rows = []
    with lmstudio_launcher(settings, out_dir) as started:
        base, headers = started.llm.base_url, started.llm.headers
        run(base, headers, "hi", "off", None)  # warm-up
        for rep in range(2):  # alternate to spread heat evenly
            for name, prompt, effort, n_max in (CASES if rep == 0 else CASES[::-1]):
                if started.abort is not None and started.abort.is_set():
                    raise RuntimeError(f"memory watchdog: {started.error()}")
                cooled = None
                if args.cooldown_seconds:
                    cooled = wait_for_thermal_equilibrium(args.cooldown_seconds, max_s=900, target_temp_c=target)
                    if not cooled["met_target"] or cooled["end"]["thermal_level"] != 0:
                        raise RuntimeError(f"Thermal baseline not reached for {name}: {cooled}")
                before = read_thermal_snapshot()
                row = dict(case=name, rep=rep, **run(base, headers, prompt, effort, n_max))
                row.update(thermal_before=before, thermal_after=read_thermal_snapshot(), cooldown=cooled)
                rows.append(row)
                (out_dir / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
                print(json.dumps(row), flush=True)
    print("results:", out_dir / "results.json")


if __name__ == "__main__":
    main()
