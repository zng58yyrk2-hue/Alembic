#!/usr/bin/env python3
"""Side-by-side report of two (or more) workbench runs, read from their session event logs only.

Shows where the time went: model thinking vs. writing, tools, re-reading old context the server had already seen
(prompt cache misses), compactions, and what was delivered. Reads files only; it never contacts the model.

    python3 scripts/compare_runs.py workspaces/20261210-143456-2abac4 workspaces/20261211-235005-6d9f8d
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness.reread_stats import reread_waste  # noqa: E402
from src.harness.web_vendor import is_vendor_copy  # noqa: E402

READ_TOKENS_PER_S = 420.0  # measured prompt reading speed on this Mac (400-540 tok/s)


def load(folder: Path):
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    return meta, events


def analyse(folder: Path) -> dict:
    meta, ev = load(folder)
    turns = [e for e in ev if e["type"] == "model_turn" and "generated_tokens" in e]
    tools = [e for e in ev if e["type"] == "tool_finished"]
    user = next((e for e in ev if e["type"] == "user_message"), {})
    end = next((e for e in reversed(ev) if e["type"] == "run_finished"), None)
    t0 = user.get("ts", ev[0]["ts"])
    t1 = end["ts"] if end else ev[-1]["ts"]
    gen = sum(t["generated_tokens"] for t in turns)
    think = sum(t.get("reasoning_tokens") or 0 for t in turns)
    model_s = sum(t.get("wall_s") or 0 for t in turns)
    ttft_s = sum(t.get("ttft_s") or 0 for t in turns)
    waste = reread_waste(ev)
    reread_tokens, reread_turns = waste["tokens"], waste["turns"]
    files = []
    task_files = folder / "files"
    if task_files.is_dir():
        for p in sorted(task_files.rglob("*")):
            rel = p.relative_to(task_files).as_posix()
            if p.is_file() and not rel.startswith(("_inputs/", "_attachments/")):
                files.append((rel, p.stat().st_size))
    first = next((e for e in ev if e["type"] == "user_message"), {})
    return {
        "folder": folder.name,
        "title": (meta.get("title") or "")[:40],
        "mode / effort": f"{meta.get('mode')} / {first.get('effort')}",
        "status": f"{meta.get('status')} ({end.get('detail') if end else 'running'})",
        "total time": f"{(t1 - t0) / 60:.1f} min",
        "model turns": len(turns),
        "generated tokens": f"{gen:,} (thinking {think:,} = {100 * think / max(gen, 1):.0f}%)",
        "avg generation speed": f"{gen / max(model_s - ttft_s, 1):.1f} tok/s",
        "time in model": f"{model_s / 60:.1f} min",
        "time in tools": f"{sum(t.get('wall_s') or 0 for t in tools) / 60:.1f} min",
        "failed tool calls": sum(1 for t in tools if not t.get("ok")),
        "re-read old output": f"{reread_turns} turns, {reread_tokens:,} tokens ≈ {reread_tokens / READ_TOKENS_PER_S:.0f} s",
        "compactions": sum(1 for e in ev if e["type"] == "messages_replaced"),
        "uses offline library": "yes" if any(is_vendor_copy(r) for r, _ in files) else "no",
        "delivered files": ", ".join(f"{r} ({max(1, round(s / 1024))} KB)" for r, s in files
                                     if not is_vendor_copy(r)) or "none",
        "answer": "empty" if not next((e.get("text") for e in reversed(ev) if e["type"] == "answer"), "")
                  else "present",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, help="also write the table as Markdown")
    a = ap.parse_args()
    reports = [analyse(p) for p in a.sessions]
    keys = list(reports[0].keys())
    lines = ["| | " + " | ".join(r["folder"] for r in reports) + " |",
             "|---|" + "---|" * len(reports)]
    lines += [f"| {k} | " + " | ".join(str(r[k]) for r in reports) + " |" for k in keys if k != "folder"]
    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
