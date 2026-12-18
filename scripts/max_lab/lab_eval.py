"""Run one engine mode on Dev problems and grade with the project's graders.

Live (lab server from lab_server.py):
    python3 -I scripts/max_lab/lab_eval.py --info INFO.json --mode max_v6 --ids a,b --out OUT.jsonl --record REC.jsonl
Replay (no model; recorded replies only, see replay.py):
    python3 -I scripts/max_lab/lab_eval.py --replay REC.jsonl --mode max_v6 --ids a,b --out OUT.jsonl
--deployment lets Max modes run without the shared matched cap (v6 still budgets itself by --cap).
Run from the repository root. Sealed test sets are refused by the dataset loader.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval.harness.graders import grade_response  # noqa: E402
from replay import RecordingClient, ReplayClient  # noqa: E402
from src.backend.dataset_loader import load_dev_dataset  # noqa: E402
from src.core.deepconf import DeepConfClient  # noqa: E402
from src.core.max_engine import Qwen4MaxEngine  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", help="lab server info JSON (live runs)")
    ap.add_argument("--replay", help="recorded replies JSONL (no model)")
    ap.add_argument("--record", help="append every model reply to this JSONL (live runs)")
    ap.add_argument("--mode", default="max_v6")
    ap.add_argument("--ids", default="")
    ap.add_argument("--dataset", default="dev_v3_main")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline", type=float, default=600.0)
    ap.add_argument("--cap", type=int, default=16384)
    ap.add_argument("--deployment", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if bool(args.info) == bool(args.replay):
        ap.error("pass exactly one of --info (live) or --replay (recorded)")
    _, problems, sha = load_dev_dataset(args.dataset, root=ROOT)
    wanted = [x for x in args.ids.split(",") if x] or [p["id"] for p in problems]
    by_id = {p["id"]: p for p in problems}
    if args.replay:
        client = ReplayClient(args.replay)
    else:
        info = json.loads(Path(args.info).read_text())
        client = DeepConfClient(info["base_url"], info["headers"],
                                vision_enabled=info.get("config", {}).get("vision") is True)
        if args.record:
            client = RecordingClient(client, args.record)
    engine = Qwen4MaxEngine(client)
    out = Path(args.out)
    for pid in wanted:
        prob = by_id[pid]
        if hasattr(client, "problem"):
            client.problem = pid
        started = time.time()
        try:
            res = engine.solve(prob["prompt"], mode=args.mode, seed=args.seed, deadline_s=args.deadline,
                               max_tokens_cap=args.cap, enforce_budget_on_max=not args.deployment,
                               max_workers_cap=args.workers)
            grade = (grade_response(prob, res.content) if not res.infra_failed
                     else {"passed": None, "reason": f"infra_failed: {res.infra_error}"})
            metrics = res.to_metrics()
            diag = dict(metrics.get("diagnostics") or {})
            diag.pop("_best_fallback_content", None)
            diag.pop("candidate_codes", None)
            row = dict(id=pid, tier=prob.get("tier"), category=prob["category"], mode=args.mode, seed=args.seed,
                       replay=bool(args.replay), passed=grade.get("passed"), reason=str(grade.get("reason"))[:400],
                       wall_s=round(res.wall_s, 1), timed_out=res.timed_out, infra_failed=res.infra_failed,
                       early_exit=res.early_exit_reason, gen_tokens=res.total_gen_tokens,
                       charged=diag.get("charged_completion_tokens"), tool_calls=res.tool_calls,
                       content=res.content, diagnostics=diag, stages=metrics.get("stages"), dataset_sha256=sha,
                       cap=args.cap, deadline=args.deadline, deployment=args.deployment, started=started)
        except Exception as exc:  # recorded so one problem (or a replay miss) does not stop the batch
            row = dict(id=pid, mode=args.mode, replay=bool(args.replay), passed=None,
                       reason=f"HARNESS_ERROR {type(exc).__name__}: {exc}", trace=traceback.format_exc()[-3000:],
                       started=started)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{pid:30s} {args.mode} passed={row.get('passed')} wall={row.get('wall_s')} "
              f"exit={row.get('early_exit')} charged={row.get('charged')} reason={row.get('reason', '')[:90]!r}",
              flush=True)


if __name__ == "__main__":
    main()
