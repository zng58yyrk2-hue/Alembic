"""Substrate speed/memory bench: one coordinated session, several server configs, same probes.

Run from the repository root:  python3 -I <this file> <out.json> [config names...]
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator  # noqa: E402
from src.backend.watchdog import LiveResourceMonitor, SafetyWatchdog  # noqa: E402
from src.core.deepconf import DeepConfClient  # noqa: E402

ENGRAM = ROOT / "models/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
CONFIGS = {
    "q8kv_iq4ple": dict(kv_type="q8_0", ple_path=None, extra_args=[]),
    "f16kv_q8ple": dict(kv_type="f16", ple_path=ENGRAM, extra_args=[]),
    "f16kv_q8ple_mtp": dict(kv_type="f16", ple_path=ENGRAM, extra_args=["--spec-type", "draft-mtp"]),
}
SHORT = [{"role": "user", "content": "Give three different proofs that the sum of the first n odd numbers is n squared. "
                                      "Be thorough and show every algebraic step."}]


def long_messages():
    problems = json.loads((ROOT / "eval/datasets/dev_v3_main.json").read_text())
    text = next(p["prompt"] for p in problems if p["id"] == "v3_main_textile_acceptance")
    return [{"role": "user", "content": text + "\n\nList every rule sentence in the document above, verbatim."}]


def rate(tr):
    decode = max(1e-6, tr.wall_s - tr.ttft_s)
    return round(tr.total_gen_tokens / decode, 2)


def probe(client, mon, wd, pid):
    out = {}
    warm = client.generate_trajectory(SHORT, branch_id="warm", reasoning_effort="low", max_tokens=64,
                                      enable_loop_guard=False)
    out["warm_tokens"] = warm.total_gen_tokens
    single = client.generate_trajectory(SHORT, branch_id="single", reasoning_effort="low", max_tokens=900,
                                        enable_loop_guard=False, seed=7)
    out["single"] = dict(tokens=single.total_gen_tokens, wall=round(single.wall_s, 2), ttft=round(single.ttft_s, 2),
                         tok_s=rate(single), finish=single.finish_reason, infra=single.infra_error)
    specs = [{"messages": SHORT, "kwargs": dict(branch_id=f"par{i}", reasoning_effort="low", max_tokens=900,
                                                 enable_loop_guard=False, seed=11 + i)} for i in range(3)]
    t0 = time.monotonic()
    par = client.generate_parallel(specs, max_workers=3)
    span = time.monotonic() - t0
    out["parallel3"] = dict(per_stream=[rate(t) for t in par], tokens=[t.total_gen_tokens for t in par],
                            aggregate_tok_s=round(sum(t.total_gen_tokens for t in par) / span, 2),
                            infra=[t.infra_error for t in par])
    longm = long_messages()
    lg = client.generate_trajectory(longm, branch_id="long", reasoning_effort="low", max_tokens=500,
                                    enable_loop_guard=False, seed=5)
    out["long"] = dict(prompt_tokens=lg.prompt_tokens, ttft=round(lg.ttft_s, 2), tok_s=rate(lg),
                       tokens=lg.total_gen_tokens, infra=lg.infra_error)
    snap = wd.check(pid)
    out["mem_after"] = dict(free_pct=snap.free_pct, rss_gib=round(snap.server_rss_gib or 0, 3),
                            swap_mib=round(snap.swap_used_mib, 1))
    out["monitor_error"] = mon.last_error
    return out


def main():
    out_path = Path(sys.argv[1])
    names = sys.argv[2:] or list(CONFIGS)
    results = {}
    with LMStudioCoordinator() as coord:
        wd = SafetyWatchdog(min_free_pct=8, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)
        for name in names:
            cfg = CONFIGS[name]
            started = time.monotonic()
            print(f"[{name}] starting server", flush=True)
            try:
                with IsolatedLlamaServer(ctx_size=65536, parallel=4, no_mmproj=True, cpu_ple=True, lazy_mode="on",
                                         kv_unified=True, ctx_checkpoints=32, watchdog=wd, gpu_lock=coord.gpu_lock,
                                         log_path=out_path.parent / f"server_{name}.log", **cfg) as srv:
                    load_s = round(time.monotonic() - started, 1)
                    with LiveResourceMonitor(wd, srv.proc.pid, interval_s=3.0) as mon:
                        client = DeepConfClient(srv.base_url, srv.headers, global_abort=mon.abort_event)
                        snap = wd.check(srv.proc.pid)
                        res = dict(load_s=load_s, mem_loaded=dict(free_pct=snap.free_pct,
                                                                    rss_gib=round(snap.server_rss_gib or 0, 3)))
                        res.update(probe(client, mon, wd, srv.proc.pid))
            except Exception as exc:  # recorded per config; the next config still runs
                res = dict(error=f"{type(exc).__name__}: {exc}")
            results[name] = res
            print(f"[{name}] {json.dumps(res)}", flush=True)
            out_path.write_text(json.dumps(results, indent=1))
            time.sleep(5)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
