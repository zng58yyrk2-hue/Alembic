"""How much memory does a really long conversation cost on this machine? (follow-up to the Phase 0 bench)

The Phase 0 bench stops a profile at 15% free memory, which this 32 GB machine already reaches at 65K context
with 4 busy slots, so it cannot answer the user's 150K+ question. This probe starts ONE server (still under the
LMStudioCoordinator lease, memory watchdog at 8% and orphan guard), fills slot 0 step by step (32K, 64K, 96K,
128K, 160K) with a recall question, and records free memory and server RSS after each step. It stops at the
first step that leaves less than --floor percent free (default 10, the scheduler's "pause new work" gear).

    python3 -I scripts/longctx_memory_probe.py --ctx-size 262144 --vision
    python3 -I scripts/longctx_memory_probe.py --ctx-size 196608
Results: a new eval/results/longctx_memory_<stamp>.json (never overwritten).
"""
import argparse
import datetime
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import phase0_harness_bench as pb  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctx-size", type=int, default=262144)
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--floor", type=int, default=10)
    ap.add_argument("--kv-type", default="q8_0")
    ap.add_argument("--checkpoints", type=int, default=32, help="--ctx-checkpoints (saved model states per slot)")
    ap.add_argument("--steps", default="32000,64000,96000,128000,160000")
    args = ap.parse_args()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = ROOT / f"eval/results/longctx_memory_{stamp}.json"
    raw = ROOT / f"eval/results/longctx_memory_{stamp}_raw"
    report = {"started": stamp, "config": vars(args), "steps": []}

    def save():
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator
    from src.backend.watchdog import LiveResourceMonitor, capture_memory_snapshot, standard_watchdog
    report["preflight_free_pct"] = capture_memory_snapshot().free_pct
    save()
    pb.SOFT_FREE_PCT = args.floor
    with LMStudioCoordinator() as coord:
        wd = standard_watchdog()
        with ExitStack() as stack:
            srv = stack.enter_context(IsolatedLlamaServer(
                ctx_size=args.ctx_size, parallel=args.parallel, kv_type=args.kv_type, vision_enabled=args.vision,
                cpu_ple=True, lazy_mode="on", kv_unified=True, ctx_checkpoints=args.checkpoints, log_path=raw / "server.log",
                watchdog=wd, gpu_lock=coord.gpu_lock))
            mon = stack.enter_context(LiveResourceMonitor(wd, srv.proc.pid, interval_s=2.0))
            time.sleep(8.0)
            report["idle"] = pb.summarize_samples(mon.drain_samples())
            save()
            print("idle", report["idle"], flush=True)
            bench = pb.Bench(srv.base_url, srv.headers, raw, monitor=mon)
            for target in [int(x) for x in args.steps.split(",") if x]:
                try:
                    secret = str(10_000_000 + target)
                    text = (f"Remember this access code: {secret}.\n" + pb.filler(bench.lines_for(target), "lc", 7)
                            + "\n\nWhat was the access code given at the very beginning? Reply with the number only.")
                    r = bench.chat([{"role": "user", "content": text}], max_tokens=24, temperature=0.0, id_slot=0,
                                   deadline_s=3600.0)
                    time.sleep(6.0)
                    bench.pressure_check()
                    tail = bench.samples[-3:]
                    step = {"target": target, "prompt_tokens": pb.prompt_tokens(r),
                            "prompt_per_second": (r.get("timings") or {}).get("prompt_per_second"),
                            "wall_s": r["wall_s"], "recalled": secret in (r.get("content") or ""),
                            "answer": (r.get("content") or "")[:40],
                            "free_pct": [s.free_pct for s in tail],
                            "rss_gib": max(((s.server_rss_gib or 0.0) for s in tail), default=None)}
                except pb.BenchStop as stop:
                    report["stopped"] = f"at {target}: {stop}"
                    save()
                    print("STOPPED", stop, flush=True)
                    break
                report["steps"].append(step)
                save()
                print(step, flush=True)
            report["memory"] = pb.summarize_samples(bench.samples)
            report["watchdog_abort"] = mon.abort_event.is_set()
    report["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    save()
    print("WROTE", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
