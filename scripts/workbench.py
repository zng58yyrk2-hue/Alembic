"""Open the local workbench (Phase 4-1): sessions, live conversation with the coordinator and its team, files,
isolated previews and the host's evidence - all on 127.0.0.1, fully offline.

    python3 -I scripts/workbench.py              # the real model; it loads when you send the first message
    python3 -I scripts/workbench.py --demo       # a scripted stand-in model, to try the page without loading 20 GB
    python3 -I scripts/workbench.py --read-only  # only watch sessions (e.g. ones the CLI or a runner is doing)

The address it prints carries a one-time token; open exactly that address. The real model is loaded only the
allowed way (LM Studio's copy is unloaded first and put back when you release the model or stop the workbench),
under the memory watchdog. Stop with Ctrl-C: running sessions are stopped and the model is released.
"""
import argparse
import signal
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.watchdog import capture_memory_snapshot  # noqa: E402
from src.harness.agent_loop import AgentConfig  # noqa: E402
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.orchestrator import UltraSettings  # noqa: E402
from src.harness.scheduler import MemoryGovernor, SlotScheduler  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.server.app import Workbench  # noqa: E402
from src.server.runtime import (  # noqa: E402
    ModelRuntime,
    RuntimeLLM,
    RuntimeSettings,
    default_slot_warmup,
    url_launcher,
)


def _free_pct():
    return capture_memory_snapshot().free_pct


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=0, help="0 picks a free port")
    ap.add_argument("--demo", action="store_true", help="scripted stand-in model; sessions kept in workspaces/.demo")
    ap.add_argument("--read-only", action="store_true", help="watch sessions only, no actions")
    ap.add_argument("--open", action="store_true", help="open the workbench in the default browser once it is ready")
    ap.add_argument("--model-url", default="", help="use a model server that is already running (dry runs)")
    defaults = RuntimeSettings()
    ap.add_argument("--ctx-size", type=int, default=defaults.ctx_size)
    ap.add_argument("--parallel", type=int, default=defaults.parallel)
    ap.add_argument("--kv-type", default=defaults.kv_type)
    ap.add_argument("--vision", action="store_true", help="load the image projector (uses memory; see V7_TODO 3-6)")
    ap.add_argument("--checkpoints", type=int, default=defaults.checkpoints)
    ap.add_argument("--checkpoint-min-step", type=int, default=defaults.checkpoint_min_step,
                    help="minimum token spacing between hybrid context checkpoints (default: 4096)")
    ap.add_argument("--cache-ram", type=int, default=defaults.cache_ram_mib)
    ap.add_argument("--cache-idle-slots", action="store_true",
                    help="re-enable llama-server idle-slot RAM eviction (disabled by default to avoid 2-min re-prefill thrashing)")
    ap.add_argument("--spec-type", default=defaults.spec_type,
                    help="lossless speculative decoding type (e.g. ngram-mod, draft-mtp, draft-dflash2, draft-dflash2,ngram-mod; 'none' disables)")
    ap.add_argument("--spec-draft-model", default=defaults.spec_draft_model,
                    help="path to speculative draft GGUF (empty auto-resolves models/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf when needed)")
    ap.add_argument("--spec-draft-ngl", type=int, default=defaults.spec_draft_ngl,
                    help="draft model GPU layers (default: 99 = full Metal GPU offload)")
    ap.add_argument("--spec-draft-n-max", type=int, default=defaults.spec_draft_n_max,
                    help="max draft tokens per speculative step (recommended 2 or 3 for Qwen4-35B MoE)")
    ap.add_argument("--spec-draft-p-min", type=float, default=defaults.spec_draft_p_min,
                    help="optional minimum draft probability (omit for draft-dflash2)")
    ap.add_argument("--prio", type=int, default=defaults.prio,
                    help="llama-server thread priority: -1 low, 0 normal, 1 medium, 2 high (default: None; macOS rejects >0 without root)")
    ap.add_argument("--slot-save-dir", default=defaults.slot_save_dir,
                    help="optional directory for llama-server --slot-save-path KV snapshots")
    ap.add_argument("--no-warmup", action="store_true", help="disable silent slot-0 prompt cache warmup after load")
    ap.add_argument("--preserve-reasoning-whitespace", action="store_true",
                    help="preserve the known Qwen4 model's reasoning whitespace when replaying history")
    ap.add_argument("--no-caffeinate", action="store_true", help="disable automatic macOS sleep prevention while model runs")
    ap.add_argument("--compact-at", type=int, default=defaults.compact_at_tokens)
    ap.add_argument("--idle-unload-minutes", type=int, default=None,
                    help="auto-release real model after N idle minutes (0 disables; default 15, demo 0)")
    ap.add_argument("--first-turn-effort", default="", choices=("", "low", "high", "xhigh", "off"),
                    help="optional turn-1 reasoning effort override (WARNING: Qwen4 puts effort in system line 1, so changing it on turn 2 invalidates prompt cache; prefer --first-turn-reasoning-cap)")
    ap.add_argument("--first-turn-reasoning-cap", type=int, default=0,
                    help="optional turn-1 thinking token cap (0 uses default; preserves prompt cache)")
    args = ap.parse_args()

    if args.read_only:
        store = SessionStore()
        bench = Workbench(store, port=args.port, memory_probe=lambda: {"free_pct": _free_pct()}).start()
        return _serve(bench, None, None, None, open_browser=args.open)

    idle_unload = (0 if args.demo else defaults.idle_unload_minutes) if args.idle_unload_minutes is None else args.idle_unload_minutes
    if idle_unload < 0 or idle_unload > 1440:
        raise SystemExit("--idle-unload-minutes must be between 0 and 1440")
    settings = RuntimeSettings(ctx_size=args.ctx_size, parallel=args.parallel, kv_type=args.kv_type,
                               vision=args.vision, checkpoints=args.checkpoints,
                               checkpoint_min_step=args.checkpoint_min_step,
                               cache_ram_mib=args.cache_ram,
                               cache_idle_slots=bool(args.cache_idle_slots),
                               spec_type=args.spec_type, spec_draft_model=args.spec_draft_model,
                               spec_draft_ngl=args.spec_draft_ngl,
                               spec_draft_n_max=args.spec_draft_n_max, spec_draft_p_min=args.spec_draft_p_min,
                               prio=args.prio, slot_save_dir=args.slot_save_dir,
                               prevent_sleep=not args.no_caffeinate, warmup_slots=not args.no_warmup,
                               compact_at_tokens=args.compact_at, idle_unload_minutes=idle_unload,
                               preserve_reasoning_whitespace=args.preserve_reasoning_whitespace)
    fake = None
    if args.demo:
        from tests.fake_llama_server import FakeLlamaServer
        from tests.workbench_demo import respond
        fake = FakeLlamaServer(respond=respond, n_slots=settings.parallel).__enter__()
        settings.label = "Demo model (scripted)"
        settings.ctx_size = 65536
        store = SessionStore(ROOT / "workspaces" / ".demo")
        launcher = url_launcher(fake.base_url, kind="demo")
    elif args.model_url:
        store = SessionStore()
        launcher = url_launcher(args.model_url, kind="url")
    else:
        store = SessionStore()
        launcher = None  # LM Studio coordinator + isolated server + watchdog
    runtime = ModelRuntime(settings, launcher, log_dir=ROOT / "eval/results/workbench_server_logs",
                           memory_probe=_free_pct,
                           warmup_fn=None if args.demo else default_slot_warmup)
    governor = None if (args.demo or args.model_url) else MemoryGovernor(
        runtime.memory_sample, model_state=runtime.scheduler_model_state)
    scheduler = SlotScheduler(settings.parallel, settings.ctx_size, governor=governor)
    first_effort = args.first_turn_effort or None
    first_cap = args.first_turn_reasoning_cap if args.first_turn_reasoning_cap > 0 else None
    ultra_compact = min(settings.compact_at_tokens, 55000)
    core = HarnessCore(RuntimeLLM(runtime), store, scheduler=scheduler,
                       solo_config=AgentConfig(compact_at_tokens=settings.compact_at_tokens,
                                               first_turn_effort=first_effort,
                                               first_turn_reasoning_cap=first_cap),
                       ultra_settings=UltraSettings(compact_at_tokens=ultra_compact,
                                                    sub_compact_at_tokens=min(ultra_compact, 35000),
                                                    first_turn_effort=first_effort,
                                                    first_turn_reasoning_cap=first_cap))
    bench = Workbench(store, port=args.port, core=core, runtime=runtime).start()
    if args.demo:
        runtime.start()  # nothing heavy to load
    return _serve(bench, core, runtime, fake, open_browser=args.open)


def _stop_on_signal(signum, _frame):
    # Closing the Terminal window sends SIGHUP: treat it like Ctrl-C so sessions stop and the model is released.
    raise KeyboardInterrupt


def _serve(bench, core, runtime, fake, *, open_browser: bool = False) -> int:
    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, _stop_on_signal)
    print(f"Workbench ready. Open this address in your browser:\n\n  {bench.url}\n\nCtrl-C to stop.", flush=True)
    if open_browser:
        try:
            webbrowser.open(bench.url)
        except Exception:
            print("(Could not open the browser automatically; copy the address above.)", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping: ending running sessions and releasing the model...", flush=True)
    finally:
        bench.stop()
        if core is not None:
            core.shutdown(60.0)
        if runtime is not None:
            runtime.release()
        if fake is not None:
            fake.__exit__(None, None, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
