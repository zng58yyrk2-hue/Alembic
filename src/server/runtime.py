"""The workbench's model runtime (Phase 4-1): load the model the one allowed way, hand it to the core, let it go.

* Loading always goes LMStudioCoordinator (unload LM Studio's copy, restore it afterwards) -> IsolatedLlamaServer
  -> memory watchdog + live monitor, exactly like the overnight runner. Nothing here loosens a guardrail.
* One supervisor thread owns those contexts from start to finish, so they are entered and left by one thread.
* The core is built once, around ``RuntimeLLM``: a stand-in client that waits while the model loads and fails a
  call cleanly when it is not loaded. It never loads the model by itself - only a user action does (sending a
  message while offline, or the load button). After a safety stop it stays down until the user loads it again.
* ``url_launcher`` serves the demo (scripted fake model) and dry runs against a server someone else started.
"""
from __future__ import annotations

import json
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

from ..core.deepconf import DeepConfClient, TrajectoryResult

MEMORY_CACHE_S = 3.0

# Sources: balanced = 12-08 overnight + 12-10 arena (q4_0 196K, 1 GB cache, 8 checkpoints; long-context 30/30);
# turbo = 12-10 morning 10-minute probe (2 slots, 229 MiB draft n=2); vision = 12-11 probe (64K, 15-16% free).
# compact_at_tokens for turbo (75K of 131K) is provisional: the 12-12 octopus run lost element names after its
# turn-72 compaction. Re-check it after the rules cleanup (roadmap 1.5).
RUNTIME_PROFILES: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "ctx_size": 196608,
        "parallel": 5,
        "kv_type": "q4_0",
        "vision": False,
        "checkpoints": 8,
        "cache_ram_mib": 1024,
        "compact_at_tokens": 115000,
        "spec_type": "ngram-mod",
        "spec_draft_model": "",
        "spec_draft_n_max": None,
        "spec_draft_p_min": None,
    },
    "turbo": {
        "ctx_size": 131072,
        "parallel": 2,
        "kv_type": "q4_0",
        "vision": False,
        "checkpoints": 4,
        "cache_ram_mib": 512,
        "compact_at_tokens": 75000,
        "spec_type": "draft-dflash2",
        "spec_draft_model": "",
        "spec_draft_n_max": 2,
        "spec_draft_p_min": None,
    },
    "vision": {
        "ctx_size": 65536,
        "parallel": 2,
        "kv_type": "q4_0",
        "vision": True,
        "checkpoints": 4,
        "cache_ram_mib": 512,
        "compact_at_tokens": 42000,
        "spec_type": "ngram-mod",
        "spec_draft_model": "",
        "spec_draft_n_max": None,
        "spec_draft_p_min": None,
    },
}


@dataclass
class RuntimeSettings:
    """Server settings measured on the 32 GB Mac (2026-12-08 overnight run): >150K context with the q4_0 cache,
    a small in-RAM prompt cache and 8 checkpoints per slot kept free memory >= 13% for hours."""
    profile: str = "balanced"
    ctx_size: int = 196608
    parallel: int = 5
    kv_type: str = "q4_0"
    vision: bool = False
    checkpoints: int = 8
    checkpoint_min_step: int = 4096
    cache_ram_mib: int = 1024
    cache_idle_slots: bool = False
    compact_at_tokens: int = 115000
    # 12-08 (Antigravity): 15 min, to give memory back to other apps. 12-12 rules audit: this Mac is dedicated to
    # the model, and a reload re-reads the whole chat (60K tokens ~ 2.5 min), so wait an hour by default.
    idle_unload_minutes: int = 60
    spec_type: str = "ngram-mod"
    spec_draft_model: str = ""
    spec_draft_ngl: int = 99
    spec_draft_n_max: Optional[int] = None
    spec_draft_p_min: Optional[float] = None
    prio: Optional[int] = None
    slot_save_dir: str = ""
    prevent_sleep: bool = True
    warmup_slots: bool = True
    label: str = "Qwen4-35B-A3B"
    preserve_reasoning_whitespace: bool = False

    def public(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Started:
    llm: Any
    sample: Optional[Callable[[], Optional[Tuple[int, float]]]] = None  # latest (free %, monotonic time)
    abort: Optional[threading.Event] = None                              # set by the watchdog
    error: Callable[[], Optional[str]] = lambda: None
    info: Dict[str, Any] = field(default_factory=dict)


class MemoryFeed:
    """Keeps the latest watchdog sample for the scheduler's memory gears (same as the overnight runner)."""

    def __init__(self, monitor, initial=None) -> None:
        self.monitor = monitor
        self.latest = initial.gear_reading(initial.sampled_monotonic) if initial is not None else None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="memory-feed", daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            for s in self.monitor.drain_samples():
                self.latest = s.gear_reading(s.sampled_monotonic)

    def sample(self) -> Optional[Tuple[int, float]]:
        return self.latest

    def __enter__(self) -> "MemoryFeed":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(5)


@contextmanager
def lmstudio_launcher(settings: RuntimeSettings, log_dir: Path, *, coord: Any = None) -> Iterator[Started]:
    from ..backend.chat_template import preserved_reasoning_template
    from ..backend.server_manager import MODEL_PATH, IsolatedLlamaServer, LMStudioCoordinator
    from ..backend.watchdog import LiveResourceMonitor, other_apps_memory, standard_watchdog
    preserve_reasoning = settings.preserve_reasoning_whitespace and not settings.vision
    template = preserved_reasoning_template(MODEL_PATH) if preserve_reasoning else None
    log_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as outer:
        active_coord = coord if coord is not None else outer.enter_context(LMStudioCoordinator())
        watchdog = standard_watchdog()  # includes the 45 s load settle window
        try:  # what else holds memory, so free-% readings from different runs can be compared (rules audit 12-12)
            (log_dir / "other_apps_memory.json").write_text(json.dumps(
                {"at": time.time(), "apps": other_apps_memory()}, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
        with ExitStack() as stack:
            extra_args = []
            if settings.cache_ram_mib >= 0:
                extra_args.extend(["--cache-ram", str(settings.cache_ram_mib)])
            if template is not None:
                template_dir = Path(stack.enter_context(TemporaryDirectory(prefix="qwen4-template-")))
                template_path = template_dir / "chat.jinja"
                template_path.write_bytes(template)
                extra_args.extend(["--chat-template-file", str(template_path)])
            draft_path = Path(settings.spec_draft_model).expanduser() if settings.spec_draft_model else None
            slot_save = Path(settings.slot_save_dir).expanduser() if settings.slot_save_dir else None
            server = stack.enter_context(IsolatedLlamaServer(
                ctx_size=settings.ctx_size, parallel=settings.parallel, kv_type=settings.kv_type,
                vision_enabled=settings.vision, cpu_ple=True, lazy_mode="on", kv_unified=True,
                ctx_checkpoints=settings.checkpoints,
                checkpoint_min_step=settings.checkpoint_min_step,
                cache_idle_slots=settings.cache_idle_slots,
                spec_type=settings.spec_type,
                spec_draft_model=draft_path,
                spec_draft_ngl=settings.spec_draft_ngl,
                spec_draft_n_max=settings.spec_draft_n_max,
                spec_draft_p_min=settings.spec_draft_p_min,
                prio=settings.prio,
                slot_save_path=slot_save,
                prevent_sleep=settings.prevent_sleep,
                log_path=log_dir / f"server_{int(time.time())}.log",
                watchdog=watchdog, gpu_lock=active_coord.gpu_lock,
                extra_args=extra_args or None))
            # Starting the server already ran the full guard. Publish that reading before waiting for a poll.
            monitor = LiveResourceMonitor(watchdog, server.proc.pid, interval_s=3.0)
            feed = MemoryFeed(monitor, initial=watchdog.previous)
            stack.enter_context(monitor)
            stack.enter_context(feed)
            llm = DeepConfClient(server.base_url, server.headers, monitor.abort_event, vision_enabled=settings.vision,
                                 native_text_reasoning=True, preserve_reasoning_whitespace=preserve_reasoning)
            yield Started(llm=llm, sample=feed.sample, abort=monitor.abort_event, error=lambda: monitor.last_error,
                          info={"kind": "lmstudio", "pid": server.proc.pid})


def url_launcher(base_url: str, headers: Optional[Dict[str, str]] = None, *, kind: str = "url"):
    @contextmanager
    def launch(settings: RuntimeSettings, log_dir: Path) -> Iterator[Started]:
        yield Started(llm=DeepConfClient(base_url, headers or {}, vision_enabled=settings.vision), info={"kind": kind})
    return launch


def _failed(branch_id: str, reason: str, message: str) -> TrajectoryResult:
    return TrajectoryResult(branch_id=branch_id, content="", reasoning="", wall_s=0.0, ttft_s=0.0, prompt_tokens=0,
                            reasoning_tokens=0, content_tokens=0, total_gen_tokens=0, finish_reason="cancelled",
                            mean_conf=0.0, min_group_conf_64=0.0, tail_conf_10pct=0.0, mean_chosen_lp=0.0,
                            pruned_early=True, prune_reason=reason, aborted=True, abort_reason=reason,
                            infra_error=message, budget_charge_tokens=0)


class ModelRuntime:
    STATES = ("offline", "starting", "ready", "stopping", "error", "safety_stopped")

    def __init__(self, settings: RuntimeSettings, launcher=None, *, log_dir: Optional[Path] = None,
                 memory_probe: Optional[Callable[[], Optional[int]]] = None,
                 idle_timeout_s: Optional[float] = None,
                 is_busy: Optional[Callable[..., bool]] = None,
                 warmup_fn: Optional[Callable[[Any, threading.Event], None]] = None) -> None:
        self.settings = settings
        self.launcher = launcher or lmstudio_launcher
        self.log_dir = log_dir or Path("eval/results/workbench_server_logs")
        self.memory_probe = memory_probe
        self.is_busy = is_busy
        self.warmup_fn = warmup_fn
        self.on_stop_runs: Optional[Callable[[], None]] = None  # set by the app: stop every running session
        self.on_profile_change: Optional[Callable[[RuntimeSettings], None]] = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._release = threading.Event()
        self._reload = threading.Event()
        self._warmup_cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._client = None
        self._sample = None
        self._model_generation = 0
        self._memory_cache: Optional[Tuple[float, Optional[int]]] = None
        self._active_calls: int = 0
        self._last_activity: Optional[float] = None
        self._idle_timeout_s: float = (
            float(idle_timeout_s)
            if idle_timeout_s is not None
            else float(max(0, settings.idle_unload_minutes) * 60)
        )
        self.state = "offline"
        self.detail: Optional[str] = None
        self.started_at: Optional[float] = None
        self.startup_s: Optional[float] = None
        self.kind: Optional[str] = None
        self.warmup_done: bool = False

    def touch(self) -> None:
        with self._lock:
            self._last_activity = time.monotonic()

    def set_idle_unload_minutes(self, minutes: int) -> Dict[str, Any]:
        if isinstance(minutes, bool) or not isinstance(minutes, int) or minutes < 0 or minutes > 1440:
            raise ValueError("idle_unload_minutes must be an integer between 0 and 1440")
        with self._lock:
            self.settings.idle_unload_minutes = minutes
            self._idle_timeout_s = float(minutes * 60)
            self._last_activity = time.monotonic()
        return self.status()

    def set_profile(self, profile: str, *, review_session: Optional[str] = None) -> Dict[str, Any]:
        if not isinstance(profile, str) or profile not in RUNTIME_PROFILES:
            raise ValueError(f"profile must be one of {', '.join(RUNTIME_PROFILES)}")
        # A host review runs between calls of one live Solo session. Only that session is exempt,
        # never an active model call. Normal switches, idle release and warmup still see all runs.
        busy = (self._is_busy() if review_session is None else
                self.is_busy is None or self.is_busy(except_session=review_session))
        if busy:
            raise RuntimeError("Wait for the current run to finish or stop it before switching profiles.")
        with self._lock:
            if self._active_calls:
                raise RuntimeError("Model calls are still running.")
            if self.state == "stopping":
                raise RuntimeError("Model is stopping; try again in a moment.")
            if self.settings.profile == profile:
                return self.status()
            prev = asdict(self.settings)
            preset = RUNTIME_PROFILES[profile]
            self.settings.profile = profile
            for key, val in preset.items():
                setattr(self.settings, key, val)
            if self.on_profile_change is not None:
                try:
                    self.on_profile_change(self.settings)
                except Exception:
                    for key, val in prev.items():
                        setattr(self.settings, key, val)
                    raise
            if self.state in ("starting", "ready"):
                self._warmup_cancel.set()
                self._ready.clear()
                self._client = None
                self.warmup_done = False
                self.state = "starting"
                self.detail = f"switching to {profile}"
                self._reload.set()
        return self.status()

    def _begin_call(self) -> None:
        self._warmup_cancel.set()
        with self._lock:
            self._active_calls += 1
            self._last_activity = time.monotonic()

    def _end_call(self) -> None:
        with self._lock:
            self._active_calls = max(0, self._active_calls - 1)
            self._last_activity = time.monotonic()

    def _is_busy(self) -> bool:
        with self._lock:
            active = self._active_calls > 0
        if active:
            return True
        if self.is_busy is not None:
            try:
                return bool(self.is_busy())
            except Exception:
                return False
        return False

    # -------------------------------------------------------------- lifecycle
    def start(self) -> Dict[str, Any]:
        with self._lock:
            if self.state not in ("starting", "ready", "stopping"):
                self.state, self.detail = "starting", None
                self._release.clear()
                self._reload.clear()
                self._thread = threading.Thread(target=self._supervise, name="model-runtime", daemon=True)
                self._thread.start()
        return self.status()

    def _supervise(self) -> None:
        final, detail = "offline", None
        try:
            with ExitStack() as session_stack:
                coord = None
                if self.launcher is lmstudio_launcher:
                    from ..backend.server_manager import LMStudioCoordinator
                    coord = session_stack.enter_context(LMStudioCoordinator())
                while True:
                    t0 = time.monotonic()
                    self._reload.clear()
                    with self._lock:
                        cur_settings = RuntimeSettings(**asdict(self.settings))
                    ctx = (
                        lmstudio_launcher(cur_settings, self.log_dir, coord=coord)
                        if coord is not None
                        else self.launcher(cur_settings, self.log_dir)
                    )
                    reloading = False
                    with ctx as started:
                        # A switch requested while this engine was still loading: do not hand it out (its settings
                        # are already stale and it would be torn down under the first request); reload at once.
                        with self._lock:
                            stale = self._reload.is_set()
                            if not stale:
                                self._client, self._sample = started.llm, started.sample
                                self.state, self.detail = "ready", None
                                self.started_at = time.time()
                                self._model_generation += 1
                                self._last_activity = time.monotonic()
                                self.startup_s = round(time.monotonic() - t0, 1)
                                self.kind = started.info.get("kind")
                                self.warmup_done = False
                        if stale:
                            reloading = True
                        else:
                            self._warmup_cancel.clear()
                            self._ready.set()
                            self._maybe_start_warmup(started.llm)
                            while True:
                                with self._lock:
                                    timeout_s = self._idle_timeout_s
                                poll_s = min(0.5, max(0.02, timeout_s / 4.0)) if 0 < timeout_s < 2.0 else 0.25
                                if self._release.wait(poll_s):
                                    break
                                if self._reload.is_set():
                                    reloading = True
                                    break
                                if started.abort is not None and started.abort.is_set():
                                    final, detail = "safety_stopped", started.error() or "memory guard tripped"
                                    break
                                if self._is_busy():
                                    self.touch()
                                    continue
                                with self._lock:
                                    timeout_s = self._idle_timeout_s
                                    last = self._last_activity
                                    mins = self.settings.idle_unload_minutes
                                if timeout_s > 0 and last is not None and (time.monotonic() - last) >= timeout_s:
                                    final = "offline"
                                    detail = (
                                        f"auto-released after {mins} min idle"
                                        if mins > 0
                                        else "auto-released after idle"
                                    )
                                    break
                        with self._lock:
                            self.state = "starting" if reloading else "stopping"
                            self._ready.clear()
                            self._client = None
                            self._sample = None
                        self._warmup_cancel.set()
                        if final == "safety_stopped" and self.on_stop_runs is not None:
                            self.on_stop_runs()  # calls already fail on the abort; this ends the runs cleanly too
                    if not reloading or self._release.is_set():
                        break
        except Exception as exc:  # refused to start (LM Studio busy, memory too low, ...) or crashed
            final, detail = ("safety_stopped" if final == "safety_stopped" else "error"), f"{type(exc).__name__}: {exc}"
        finally:
            with self._lock:
                self._client, self._sample = None, None
                self._ready.clear()
                self._reload.clear()
                self.state, self.detail = final, detail
                self.started_at = None

    def _maybe_start_warmup(self, client: Any) -> None:
        """Silently prime slot 0's system/tool prefix cache while idle; yields immediately if a user request arrives."""
        fn = self.warmup_fn
        if fn is None or not self.settings.warmup_slots:
            return
        if self._is_busy() or self._release.is_set() or self._warmup_cancel.is_set():
            return
        cancel = self._warmup_cancel
        profile = self.settings.profile

        def run() -> None:
            try:
                if cancel.is_set() or self._release.is_set() or self._is_busy():
                    return
                if fn is default_slot_warmup:
                    fn(client, cancel, profile=profile)
                else:
                    fn(client, cancel)
                if not cancel.is_set() and not self._release.is_set():
                    with self._lock:
                        self.warmup_done = True
            except Exception:
                pass  # Warmup is purely opportunistic and must never disturb model readiness.

        threading.Thread(target=run, name="model-warmup", daemon=True).start()

    def release(self, timeout: float = 120.0) -> Dict[str, Any]:
        thread = self._thread
        with self._lock:
            early = self.state not in ("starting", "ready")
            if not early:
                self._warmup_cancel.set()
                self._reload.clear()
                self._release.set()
        if early:
            return self.status()
        if thread is not None:
            thread.join(timeout)
        return self.status()

    # -------------------------------------------------------------- for the core
    def wait_client(self, cancel: Optional[threading.Event] = None, timeout: float = 600.0):
        """The live client, waiting while the model loads; None when it is not (being) loaded."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                state, client = self.state, self._client
            if state == "ready" and client is not None:
                return client
            if state != "starting":
                return None
            if cancel is not None and cancel.is_set():
                return None
            self._ready.wait(0.5)
        return None

    def scheduler_model_state(self) -> Tuple[bool, int]:
        with self._lock:
            return self.state == "ready", self._model_generation

    def memory_sample(self) -> Optional[Tuple[int, float]]:
        """For the scheduler's memory gears: the watchdog's reading while the model runs, else a direct one."""
        sample = self._sample
        reading = sample() if sample is not None else None
        if reading is not None:
            return reading
        free = self.free_pct()
        cached = self._memory_cache
        return None if free is None or cached is None else (cached[1], cached[0])

    def free_pct(self) -> Optional[int]:
        sample = self._sample
        reading = sample() if sample is not None else None
        if reading is not None:
            return reading[0]
        if self.memory_probe is None:
            return None
        taken, value = self._memory_cache or (None, None)
        if taken is None or time.monotonic() - taken > MEMORY_CACHE_S:
            try:
                value = self.memory_probe()
            except Exception:
                value = None
            self._memory_cache = (time.monotonic(), value)
        return value

    def status(self) -> Dict[str, Any]:
        busy = self._is_busy()
        with self._lock:
            state = self.state
            detail = self.detail
            kind = self.kind
            startup_s = self.startup_s
            started_at = self.started_at
            last = self._last_activity
            timeout_s = self._idle_timeout_s
            warmup_done = self.warmup_done
            settings_pub = self.settings.public()
        idle_s = None
        idle_remaining_s = None
        if state == "ready" and last is not None:
            idle_s = 0 if busy else round(max(0.0, time.monotonic() - last))
            if timeout_s > 0:
                idle_remaining_s = round(timeout_s) if busy else round(max(0.0, timeout_s - (time.monotonic() - last)))
        return {"state": state, "detail": detail, "kind": kind, "startup_s": startup_s,
                "up_s": None if started_at is None else round(time.time() - started_at),
                "idle_unload_minutes": settings_pub["idle_unload_minutes"],
                "idle_s": idle_s, "idle_remaining_s": idle_remaining_s,
                "warmup_done": warmup_done,
                "settings": settings_pub}


def default_slot_warmup(
    client: Any,
    cancel: threading.Event,
    *,
    slot: int = 0,
    effort: str = "high",
    profile: str = "balanced",
) -> None:
    """Prime slot 0 with ONLY the active profile's default system prompt + tool definitions (no dummy user turn).

    In ``turbo`` mode (where Ultra is disabled), warm Work (SOLO_SYSTEM + solo tools) so Turn 1 hits ~98% cache
    instead of wasting ~5s warming Ultra prompts that Turbo never runs. In ``balanced`` mode, warm Ultra main.
    Ending right after the system+tools prefix (via /apply-template + /completion n_predict=0) places the
    Qwen4 Gated DeltaNet recurrent checkpoint BEFORE the user's real first message.
    """
    if cancel.is_set():
        return
    from ..harness import tools as T
    from ..harness.agent_loop import SOLO_SYSTEM, SOLO_TOOLS, TODO_TOOL
    from ..harness.dispatch import SPAWN_TOOL
    from ..harness.orchestrator import MAIN_SYSTEM, PLAYBOOK_TOOL, SEND_BACK_TOOL
    from ..harness.visual import check_visual_tool
    from ..harness.web_search import FETCH_URL_TOOL, WEB_SEARCH_TOOL, with_web_prompt

    names = [n for n in SOLO_TOOLS if n != "update_todo"]
    base_specs = (
        T.tool_specs(names)
        + ([TODO_TOOL] if "update_todo" in SOLO_TOOLS else [])
        + [check_visual_tool(None, None)["spec"], WEB_SEARCH_TOOL, FETCH_URL_TOOL]
    )
    if profile in ("turbo", "vision"):
        specs = base_specs
        sys_only = [{"role": "system", "content": with_web_prompt(SOLO_SYSTEM)}]
    else:
        specs = base_specs + [SPAWN_TOOL, SEND_BACK_TOOL, PLAYBOOK_TOOL]
        sys_only = [{"role": "system", "content": with_web_prompt(MAIN_SYSTEM)}]
    if hasattr(client, "warm_slot_prefix"):
        client.warm_slot_prefix(
            sys_only,
            tools=specs,
            reasoning_effort=effort,
            id_slot=slot,
            timeout_s=30.0,
            cancel_event=cancel,
        )
        return
    client.generate_trajectory(
        [*sys_only, {"role": "user", "content": "."}],
        branch_id="slot_warmup",
        reasoning_effort=effort,
        max_tokens=1,
        reasoning_cap=1,
        answer_budget_on_force=1,
        tools=specs,
        id_slot=slot,
        cache_prompt=True,
        temperature=0.0,
        logprobs=False,
        cancel_event=cancel,
        deadline_monotonic=time.monotonic() + 30.0,
    )


class RuntimeLLM:
    """The client the core holds for its whole life; each call goes to whatever model is loaded right now."""

    def __init__(self, runtime: ModelRuntime) -> None:
        self.runtime = runtime

    @property
    def vision_enabled(self) -> bool:
        return bool(self.runtime.settings.vision)

    def count_prompt_tokens(self, messages, tools=None, **kwargs) -> Optional[int]:
        """Use the currently loaded client's /tokenize endpoint without triggering a lazy model load."""
        with self.runtime._lock:
            client = self.runtime._client if self.runtime.state == "ready" else None
        if client is None or not hasattr(client, "count_prompt_tokens"):
            return None
        return client.count_prompt_tokens(messages, tools=tools, **kwargs)

    def generate_trajectory(self, messages, **kwargs) -> TrajectoryResult:
        branch = kwargs.get("branch_id", "b0")
        cancel = kwargs.get("cancel_event")
        deadline = kwargs.get("deadline_monotonic")
        timeout = 600.0 if deadline is None else min(600.0, deadline - time.monotonic())
        client = self.runtime.wait_client(cancel, timeout=timeout)
        if client is None:
            if cancel is not None and cancel.is_set():
                return _failed(branch, "sibling_early_exit", None)
            if deadline is not None and time.monotonic() >= deadline:
                return _failed(branch, "deadline_exceeded", None)
            state = self.runtime.state
            why = {"safety_stopped": "the memory guard stopped the model; load it again when memory allows",
                   "error": f"the model failed to load ({self.runtime.detail})"}.get(state, "the model is not loaded")
            return _failed(branch, "model_offline", why)
        self.runtime._begin_call()
        try:
            return client.generate_trajectory(messages, **kwargs)
        finally:
            self.runtime._end_call()
