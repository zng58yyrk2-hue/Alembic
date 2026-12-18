"""Long-lived lab llama-server under the project's own safety machinery.

Unloads LM Studio's Qwen4 (and restores it on exit) through LMStudioCoordinator, starts IsolatedLlamaServer,
and polls the memory watchdog. Writes connection info to --info; exits (stopping the server and restoring
LM Studio) when --stop appears, --max-hours passes, or the watchdog trips. Run from the repository root.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator  # noqa: E402
from src.backend.watchdog import LiveResourceMonitor, SafetyWatchdog  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", required=True)
    ap.add_argument("--stop", required=True)
    ap.add_argument("--kv-type", default="q8_0")
    ap.add_argument("--ple", default="", help="optional higher-precision memory table; default keeps the benchmark substrate")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--ctx-size", type=int, default=65536)
    ap.add_argument("--vision", action="store_true", help="load the optional multimodal projector")
    ap.add_argument("--extra", default="")
    ap.add_argument("--min-free-pct", type=int, default=8)
    ap.add_argument("--max-hours", type=float, default=8.0)
    args = ap.parse_args()
    info, stop = Path(args.info), Path(args.stop)
    stop.unlink(missing_ok=True)
    info.unlink(missing_ok=True)
    ends = time.monotonic() + args.max_hours * 3600
    with LMStudioCoordinator() as coord:
        wd = SafetyWatchdog(min_free_pct=args.min_free_pct, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)
        with IsolatedLlamaServer(ctx_size=args.ctx_size, parallel=args.parallel, kv_type=args.kv_type,
                                 vision_enabled=args.vision, cpu_ple=True, lazy_mode="on", kv_unified=True, ctx_checkpoints=32,
                                 ple_path=Path(args.ple) if args.ple else None,
                                 extra_args=args.extra.split() if args.extra else [],
                                 log_path=info.parent / "lab_server.log", watchdog=wd,
                                 gpu_lock=coord.gpu_lock) as srv:
            with LiveResourceMonitor(wd, srv.proc.pid, interval_s=3.0) as mon:
                info.write_text(json.dumps({"base_url": srv.base_url, "headers": srv.headers, "pid": srv.proc.pid,
                                            "config": vars(args), "started": time.time()}))
                print(f"READY {srv.base_url}", flush=True)
                last = 0.0
                while True:
                    if stop.exists():
                        print("STOP requested", flush=True)
                        break
                    if time.monotonic() > ends:
                        print("MAX HOURS reached", flush=True)
                        break
                    if mon.abort_event.is_set():
                        print(f"WATCHDOG ABORT: {mon.last_error}", flush=True)
                        break
                    if srv.proc.poll() is not None:
                        print(f"SERVER EXITED rc={srv.proc.returncode}", flush=True)
                        break
                    if time.monotonic() - last > 60:
                        samples = mon.drain_samples()
                        if samples:
                            s = samples[-1]
                            print(f"MEM free={s.free_pct}% rss={s.server_rss_gib:.2f}GiB swap={s.swap_used_mib:.0f}MiB",
                                  flush=True)
                        last = time.monotonic()
                    time.sleep(1.0)
    info.unlink(missing_ok=True)
    print("EXITED CLEANLY", flush=True)


if __name__ == "__main__":
    main()
