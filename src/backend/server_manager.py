"""Hardened isolated llama-server lifecycle manager with FULL-LIFECYCLE atomic flock GPU lease (A2),
structured fail-closed `lms ps --json` inspection, targeted Qwen4 unload/restore verification,
process-group cleanup, transaction log, and fail-safe manual-intervention stop.

Lifecycle under ONE continuous fcntl.flock:
  1. Acquire atomic GPU lock -> log tx event
  2. Structured `lms ps --json` check (fail-closed on any error or non-idle/busy model!)
  3. Targeted unload of confirmed Qwen4 LM Studio instances -> verify ZERO Qwen4 servers running & unloaded in lms ps
  4. Start isolated llama-server on 127.0.0.1 -> wait /health -> watchdog check
  5. Stop isolated llama-server (SIGTERM -> SIGKILL pg) -> verify PID dead & ZERO Qwen4 servers running
  6. Restore unloaded Qwen4 LM Studio instance(s) -> verify alive & IDLE in `lms ps --json`
  7. Release atomic GPU lock -> log tx event
"""
from __future__ import annotations

import datetime
import fcntl
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import resolved_paths
from .watchdog import SafetyWatchdog, find_qwen4_servers

ROOT = Path(__file__).resolve().parents[2]
# Machine-specific paths come from configs/runtime.local.json when present (see src/backend/config.py);
# the defaults are the exact substrate every recorded benchmark used.
_PATHS = resolved_paths()
LLAMA_SERVER_BIN = _PATHS["llama_server_bin"]
MODEL_PATH = _PATHS["model_path"]
MMPROJ_PATH = _PATHS["mmproj_path"]
DRAFT_MODEL_PATH = _PATHS["draft_model_path"]
LMS_BIN = _PATHS["lms_bin"]
GPU_LOCK_PATH = Path("/tmp/qwen4_35b_max_gpu.lock")
DEFAULT_TX_LOG_PATH = ROOT / "eval/results/gpu_lease_tx.jsonl"
DRAFT_REQUIRED_SPEC_TYPES = frozenset({
    "draft-simple",
    "draft-eagle3",
    "draft-dflash",
    "draft-dflash2",
    "draft-dspark",
    "draft-lilicorr",
})


def spec_needs_draft_model(spec_type: Optional[str]) -> bool:
    """Return True when a comma-separated --spec-type requires an external --spec-draft-model GGUF."""
    if not spec_type:
        return False
    parts = {p.strip().lower() for p in str(spec_type).split(",") if p.strip()}
    return bool(parts & DRAFT_REQUIRED_SPEC_TYPES)


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _append_tx_log(tx_log_path: Path, event: str, tx_id: str, details: Optional[Dict[str, Any]] = None) -> None:
    try:
        tx_log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "tx_id": tx_id,
            "pid": os.getpid(),
            "event": event,
            "details": details or {},
        }
        with open(tx_log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        # Never mask primary hardware safety errors due to telemetry write issues
        pass


def parse_lms_ps_json(raw_stdout: str) -> List[Dict[str, Any]]:
    """Fail-closed parser for `lms ps --json`. Raises RuntimeError on invalid or unexpected structure."""
    text = (raw_stdout or "").strip()
    if not text:
        raise RuntimeError("LMS_PS_PARSE_FAIL_CLOSED: empty stdout from `lms ps --json`")
    try:
        data = json.loads(text)
    except Exception as exc:
        raise RuntimeError(f"LMS_PS_PARSE_FAIL_CLOSED: invalid JSON from `lms ps --json`: {type(exc).__name__}: {exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError(f"LMS_PS_PARSE_FAIL_CLOSED: expected JSON list, got {type(data).__name__}")
    validated: List[Dict[str, Any]] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            raise RuntimeError(f"LMS_PS_PARSE_FAIL_CLOSED: element {idx} is not an object")
        ident = item.get("identifier")
        mkey = item.get("modelKey")
        if not isinstance(ident, str) or not ident or not isinstance(mkey, str) or not mkey:
            raise RuntimeError(f"LMS_PS_PARSE_FAIL_CLOSED: missing identifier/modelKey in element {idx}: {item!r}")
        validated.append(item)
    return validated


def list_lms_models_strict(
    *,
    lms_bin: Path = LMS_BIN,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> List[Dict[str, Any]]:
    """Query `lms ps --json` and fail closed on non-zero return code, timeout, or parse failure."""
    res = runner([str(lms_bin), "ps", "--json"], capture_output=True, text=True, timeout=15)
    if res.returncode != 0:
        raise RuntimeError(
            f"LMS_PS_FAIL_CLOSED: `lms ps --json` exited {res.returncode}: "
            f"{(res.stderr or res.stdout or '').strip()[:300]}"
        )
    return parse_lms_ps_json(res.stdout)


def runtime_state_dir(lock_path: Path) -> Path:
    """Crash-recovery records live beside the GPU lock, so they share its lifetime and test isolation."""
    return Path(lock_path).parent / "qwen4_35b_max_state"


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return None


def _is_recorded_server(proc: Dict[str, Any], record: Dict[str, Any]) -> bool:
    """PID and the exact --port argument must both match, so a recycled PID is never killed."""
    command = str(proc.get("command") or "") + " "
    return (proc.get("pid") == record.get("pid") and "/llama-server " in command
            and f"--port {record.get('port')} " in command)


def reclaim_orphaned_server(
    state_dir: Path,
    log: Callable[[str, Dict[str, Any]], None],
    *,
    find_servers_fn: Callable[..., List[dict]] = find_qwen4_servers,
    kill_fn: Callable[[int, int], None] = os.killpg,
    wait_s: float = 15.0,
) -> List[int]:
    """Stop a llama-server that this project started under a previous, now dead, lock owner.

    Must be called while holding the GPU lock: flock is released when its holder dies, so a server still listed
    in the record belongs to nobody. Servers that are not in the record are never touched.
    """
    pidfile = Path(state_dir) / "server.json"
    record = _read_json(pidfile)
    if not isinstance(record, dict):
        pidfile.unlink(missing_ok=True)
        return []
    reclaimed: List[int] = []
    for proc in find_servers_fn(include_raw_command=True):
        if not _is_recorded_server(proc, record):
            continue
        pid = int(record["pid"])
        for sig, budget in ((signal.SIGTERM, wait_s), (signal.SIGKILL, 5.0)):
            try:
                kill_fn(pid, sig)
            except ProcessLookupError:
                break
            except PermissionError:
                log("manual_intervention_required", {"phase": "orphan_kill_denied", "pid": pid})
                raise RuntimeError(f"MANUAL_INTERVENTION_SAFE_STOP: cannot signal orphaned llama-server {pid}")
            end = time.monotonic() + budget
            while time.monotonic() < end and any(_is_recorded_server(p, record)
                                                 for p in find_servers_fn(include_raw_command=True)):
                time.sleep(0.3)
            if not any(_is_recorded_server(p, record) for p in find_servers_fn(include_raw_command=True)):
                break
        if any(_is_recorded_server(p, record) for p in find_servers_fn(include_raw_command=True)):
            log("manual_intervention_required", {"phase": "orphan_still_alive", "pid": pid})
            raise RuntimeError(f"MANUAL_INTERVENTION_SAFE_STOP: orphaned llama-server {pid} refused to exit")
        reclaimed.append(pid)
        log("orphan_reclaimed", {"server_pid": pid, "port": record.get("port")})
    pidfile.unlink(missing_ok=True)
    return reclaimed


# Runs in its own session with the owner's end of a pipe on stdin. EOF means the owner exited or crashed;
# the guard then stops the server if (and only if) that exact server is still running.
_GUARD_CODE = r"""
import os, signal, subprocess, sys, time
pid, port = int(sys.argv[1]), sys.argv[2]
sys.stdin.buffer.read()
def alive():
    try:
        out = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True,
                             timeout=5).stdout
    except Exception:
        return False
    return "/llama-server " in out and ("--port " + port + " ") in (out.strip() + " ")
for sig, budget in ((signal.SIGTERM, 15.0), (signal.SIGKILL, 5.0)):
    if not alive():
        break
    try:
        os.killpg(pid, sig)
    except Exception:
        break
    end = time.monotonic() + budget
    while time.monotonic() < end and alive():
        time.sleep(0.3)
"""


def _is_qwen4_entry(entry: Dict[str, Any]) -> bool:
    hay = " ".join(
        str(entry.get(k) or "") for k in ("identifier", "modelKey", "path", "displayName", "indexedModelIdentifier")
    ).lower()
    return "qwen4" in hay


class AtomicGPULock:
    """Process-wide exclusive non-blocking fcntl.flock covering the entire GPU experiment lifecycle."""

    def __init__(
        self,
        lock_path: Path = GPU_LOCK_PATH,
        tx_log_path: Path = DEFAULT_TX_LOG_PATH,
        tx_id: Optional[str] = None,
    ) -> None:
        self.lock_path = Path(lock_path)
        self.tx_log_path = Path(tx_log_path)
        self.tx_id = tx_id or secrets.token_hex(6)
        self._fh = None
        self._held = False

    @property
    def held(self) -> bool:
        return self._held

    def log(self, event: str, details: Optional[Dict[str, Any]] = None) -> None:
        _append_tx_log(self.tx_log_path, event, self.tx_id, details)

    def acquire(self, owner_tag: str = "gpu_lease") -> None:
        if self._held:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.close()
            raise RuntimeError(f"ATOMIC GPU LOCK BUSY: another Qwen4-35B-Max process holds {self.lock_path}")
        except Exception:
            fh.close()
            raise
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"owner_pid": os.getpid(), "tx_id": self.tx_id, "owner": owner_tag, "ts": time.time()}))
        fh.flush()
        self._fh = fh
        self._held = True
        self.log("lock_acquired", {"lock_path": str(self.lock_path), "owner": owner_tag})

    def release(self) -> None:
        if not self._held:
            return
        try:
            if self._fh is not None:
                try:
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
                finally:
                    self._fh.close()
        finally:
            self._fh = None
            self._held = False
            self.log("lock_released", {"lock_path": str(self.lock_path)})

    def __enter__(self) -> "AtomicGPULock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


class LMStudioCoordinator:
    """Atomically coordinates FULL GPU lifecycle under a single fcntl.flock:
    acquire lock -> fail-closed `lms ps --json` check -> refuse if busy -> targeted Qwen4 unload & verify dead
    -> yield held gpu_lock to IsolatedLlamaServer -> verify zero Qwen4 servers -> restore & verify alive/IDLE
    -> release lock.

    On unexpected state during restore/cleanup, logs `manual_intervention_required` and stops safely without double-load.
    """

    def __init__(
        self,
        restore_identifier: str = "qwen4-optimized",
        restore_model_key: str = "qwen4-35b-a3b",
        *,
        lock_path: Path = GPU_LOCK_PATH,
        tx_log_path: Path = DEFAULT_TX_LOG_PATH,
        lms_bin: Path = LMS_BIN,
        allow_preempt_busy: bool = False,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        find_servers_fn: Callable[..., List[dict]] = find_qwen4_servers,
    ) -> None:
        self.restore_identifier = restore_identifier
        self.restore_model_key = restore_model_key
        self.lms_bin = Path(lms_bin)
        self.allow_preempt_busy = allow_preempt_busy
        self._runner = runner
        self._find_servers = find_servers_fn
        self.gpu_lock = AtomicGPULock(lock_path=lock_path, tx_log_path=tx_log_path)
        self._unloaded_models: List[Dict[str, Any]] = []
        self.state_dir = runtime_state_dir(lock_path)
        self._pending_path = self.state_dir / "lms_pending_restore.json"

    def _list_strict(self) -> List[Dict[str, Any]]:
        return list_lms_models_strict(lms_bin=self.lms_bin, runner=self._runner)

    def _save_pending(self) -> None:
        """Persist what must be reloaded into LM Studio, so a crashed owner's debt survives it."""
        if self._unloaded_models:
            _write_json_atomic(self._pending_path, self._unloaded_models)
        else:
            self._pending_path.unlink(missing_ok=True)

    def _adopt_pending(self, loaded_all: List[Dict[str, Any]]) -> None:
        pending = _read_json(self._pending_path)
        if not isinstance(pending, list):
            self._pending_path.unlink(missing_ok=True)
            return
        loaded_ids = {m.get("identifier") for m in loaded_all}
        adopted = [e for e in pending if isinstance(e, dict) and isinstance(e.get("identifier"), str)
                   and isinstance(e.get("modelKey"), str) and e["identifier"] not in loaded_ids]
        known = {e["identifier"] for e in self._unloaded_models}
        self._unloaded_models.extend(e for e in adopted if e["identifier"] not in known)
        if adopted:
            self.gpu_lock.log("pending_restore_adopted", {"entries": adopted})
        self._save_pending()

    def recover(self) -> List[int]:
        """Clean up after a crashed owner without starting anything: stop its orphaned server and reload the
        LM Studio models it had unloaded."""
        self.gpu_lock.acquire(owner_tag="LMStudioCoordinator.recover")
        try:
            reclaimed = reclaim_orphaned_server(self.state_dir, self.gpu_lock.log, find_servers_fn=self._find_servers)
            self._adopt_pending(self._list_strict())
            self._restore_and_verify()
            return reclaimed
        finally:
            self.gpu_lock.release()

    def __enter__(self) -> "LMStudioCoordinator":
        self.gpu_lock.acquire(owner_tag="LMStudioCoordinator")
        try:
            reclaim_orphaned_server(self.state_dir, self.gpu_lock.log, find_servers_fn=self._find_servers)
            loaded_all = self._list_strict()
            self._adopt_pending(loaded_all)
            self.gpu_lock.log(
                "lms_ps_checked",
                {
                    "loaded": [
                        {
                            "identifier": m.get("identifier"),
                            "modelKey": m.get("modelKey"),
                            "status": m.get("status"),
                            "queued": m.get("queued"),
                        }
                        for m in loaded_all
                    ]
                },
            )

            # Fail closed if foreground LM Studio has any busy/queued inference (never preempt active user session!)
            if not self.allow_preempt_busy:
                for m in loaded_all:
                    st = str(m.get("status") or "").lower()
                    queued = int(m.get("queued") or 0)
                    if st not in ("idle", "") or queued > 0:
                        self.gpu_lock.log("abort_busy_foreground", {"model": m.get("identifier"), "status": st, "queued": queued})
                        raise RuntimeError(
                            f"SAFE_ABORT_FOREGROUND_BUSY: LM Studio model {m.get('identifier')!r} "
                            f"is active (status={st!r}, queued={queued}); refusing to preempt."
                        )

            qwen4_loaded = [m for m in loaded_all if _is_qwen4_entry(m)]
            other_loaded = [m for m in loaded_all if not _is_qwen4_entry(m)]
            if other_loaded:
                # Fail closed on unexpected non-Qwen4 models occupying unified memory
                self.gpu_lock.log(
                    "abort_unexpected_other_models",
                    {"other_models": [m.get("identifier") for m in other_loaded]},
                )
                raise RuntimeError(
                    f"MANUAL_INTERVENTION_SAFE_STOP: Unexpected non-Qwen4 LM Studio model(s) loaded: "
                    f"{[m.get('identifier') for m in other_loaded]}. Refusing to touch unrelated models or risk OOM."
                )

            if qwen4_loaded:
                for m in qwen4_loaded:
                    ident = m["identifier"]
                    mkey = m["modelKey"]
                    res = self._runner(
                        [str(self.lms_bin), "unload", ident],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if res.returncode != 0:
                        self.gpu_lock.log("unload_failed", {"identifier": ident, "rc": res.returncode})
                        raise RuntimeError(
                            f"Failed to unload LM Studio instance {ident!r}: {(res.stderr or res.stdout).strip()}"
                        )
                    self._unloaded_models.append(
                        {
                            "identifier": ident,
                            "modelKey": mkey,
                            "contextLength": m.get("contextLength"),
                            "parallel": m.get("parallel"),
                        }
                    )
                    self._save_pending()

                # Wait and verify BOTH OS process table AND `lms ps --json` confirm Qwen4 is completely unloaded
                deadline = time.monotonic() + 30.0
                verified_gone = False
                while time.monotonic() < deadline:
                    procs = self._find_servers(include_raw_command=False)
                    remaining_lms = [m for m in self._list_strict() if _is_qwen4_entry(m)]
                    if not procs and not remaining_lms:
                        verified_gone = True
                        break
                    time.sleep(0.5)

                if not verified_gone:
                    self.gpu_lock.log(
                        "manual_intervention_required",
                        {
                            "phase": "unload_verify",
                            "procs": self._find_servers(include_raw_command=False),
                        },
                    )
                    raise RuntimeError(
                        "MANUAL_INTERVENTION_SAFE_STOP: LM Studio Qwen4 llama-server did not exit cleanly within 30s "
                        "after targeted unload. Stopping safely without launching a second model."
                    )

                self.gpu_lock.log("unloaded_verified", {"unloaded": self._unloaded_models})
                time.sleep(1.5)
            else:
                # Even if lms ps reports empty, confirm no stray Qwen4 llama-server process exists
                stray = self._find_servers(include_raw_command=False)
                if stray:
                    self.gpu_lock.log("manual_intervention_required", {"phase": "pre_enter_stray", "procs": stray})
                    raise RuntimeError(
                        f"MANUAL_INTERVENTION_SAFE_STOP: Found unmanaged running Qwen4 llama-server(s): {stray}"
                    )
            return self
        except Exception:
            # Release lock cleanly on __enter__ failure (never leave orphaned lock!)
            try:
                if self._unloaded_models and not self._find_servers(include_raw_command=False):
                    self._restore_and_verify()
            except Exception as restore_exc:
                self.gpu_lock.log("enter_rollback_restore_failed", {"error": f"{type(restore_exc).__name__}: {restore_exc}"})
            finally:
                self.gpu_lock.release()
            raise

    def _restore_and_verify(self) -> None:
        if not self._unloaded_models:
            return
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and self._find_servers(include_raw_command=False):
            time.sleep(0.5)
        lingering = self._find_servers(include_raw_command=False)
        if lingering:
            self.gpu_lock.log("manual_intervention_required", {"phase": "pre_restore_lingering", "procs": lingering})
            raise RuntimeError(
                f"MANUAL_INTERVENTION_SAFE_STOP: Cannot restore LM Studio model because Qwen4 llama-server "
                f"is still running: {lingering}"
            )

        for entry in list(self._unloaded_models):
            ident = entry["identifier"]
            mkey = entry["modelKey"]
            res = self._runner(
                [str(self.lms_bin), "load", mkey, "--identifier", ident, "-y"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode != 0:
                self.gpu_lock.log(
                    "manual_intervention_required",
                    {"phase": "restore_load", "identifier": ident, "modelKey": mkey, "rc": res.returncode},
                )
                raise RuntimeError(
                    f"MANUAL_INTERVENTION_SAFE_STOP: Failed to restore LM Studio model {ident!r} ({mkey!r}): "
                    f"{(res.stderr or res.stdout).strip()}"
                )

            # Verify restored model is actually alive and IDLE in `lms ps --json`
            v_deadline = time.monotonic() + 30.0
            alive_ok = False
            last_seen = None
            while time.monotonic() < v_deadline:
                loaded_now = self._list_strict()
                matched = [m for m in loaded_now if m.get("identifier") == ident]
                if matched:
                    last_seen = matched[0]
                    if str(last_seen.get("status") or "").lower() == "idle":
                        alive_ok = True
                        break
                time.sleep(0.5)

            if not alive_ok:
                self.gpu_lock.log(
                    "manual_intervention_required",
                    {"phase": "restore_verify_alive", "identifier": ident, "last_seen": last_seen},
                )
                raise RuntimeError(
                    f"MANUAL_INTERVENTION_SAFE_STOP: Restored LM Studio model {ident!r} did not report IDLE "
                    f"in `lms ps --json` within 30s (last_seen={last_seen!r})."
                )
            self.gpu_lock.log("restored_verified", {"identifier": ident, "modelKey": mkey, "status": "idle"})
            self._unloaded_models.remove(entry)
            self._save_pending()

        self._unloaded_models.clear()
        self._save_pending()

    def __exit__(self, exc_type, exc, tb) -> None:
        restore_err: Optional[Exception] = None
        try:
            self._restore_and_verify()
        except Exception as err:
            restore_err = err
        finally:
            self.gpu_lock.release()
        if restore_err is not None and exc_type is None:
            raise restore_err


class IsolatedLlamaServer:
    """Context-managed isolated llama-server on 127.0.0.1.

    Supports either:
    - Sharing an already-held `AtomicGPULock` from `LMStudioCoordinator(gpu_lock=...)` (recommended: full-lifecycle lock!), OR
    - Acquiring its own `AtomicGPULock` when used standalone.
    Always verifies server process is truly dead before exiting stop().
    """

    def __init__(
        self,
        *,
        ctx_size: int = 50176,
        parallel: int = 1,
        kv_type: str = "f16",
        no_mmproj: bool = True,
        vision_enabled: bool = False,
        cpu_ple: bool = True,
        lazy_mode: str = "on",
        kv_unified: bool = True,
        ctx_checkpoints: int = 32,
        checkpoint_min_step: Optional[int] = 4096,
        cache_idle_slots: bool = False,
        threads: int = 7,
        ple_path: Optional[Path] = None,
        spec_type: Optional[str] = None,
        spec_draft_model: Optional[Path] = None,
        spec_draft_ngl: Optional[int] = 99,
        spec_draft_n_max: Optional[int] = None,
        spec_draft_p_min: Optional[float] = None,
        prio: Optional[int] = None,
        slot_save_path: Optional[Path] = None,
        log_verbosity: Optional[int] = None,
        prevent_sleep: bool = False,
        extra_args: Optional[List[str]] = None,
        log_path: Optional[Path] = None,
        watchdog: Optional[SafetyWatchdog] = None,
        gpu_lock: Optional[AtomicGPULock] = None,
    ) -> None:
        self.ctx_size = ctx_size
        self.parallel = parallel
        self.kv_type = kv_type
        self.vision_enabled = vision_enabled or not no_mmproj
        self.no_mmproj = not self.vision_enabled
        self.cpu_ple = cpu_ple
        self.lazy_mode = lazy_mode
        self.kv_unified = kv_unified
        self.ctx_checkpoints = ctx_checkpoints
        self.checkpoint_min_step = checkpoint_min_step
        self.cache_idle_slots = bool(cache_idle_slots)
        self.threads = threads
        self.ple_path = Path(ple_path) if ple_path else None
        self.spec_type = (spec_type or "").strip() or None
        self.spec_draft_model = Path(spec_draft_model).expanduser() if spec_draft_model else None
        self.spec_draft_ngl = spec_draft_ngl
        self.spec_draft_n_max = spec_draft_n_max
        self.spec_draft_p_min = spec_draft_p_min
        self.prio = prio
        self.slot_save_path = Path(slot_save_path).expanduser() if slot_save_path else None
        self.log_verbosity = log_verbosity
        self.prevent_sleep = bool(prevent_sleep)
        self.extra_args = extra_args or []
        self.log_path = log_path
        self.watchdog = watchdog or SafetyWatchdog()

        self.port = _pick_free_port()
        self.api_key = secrets.token_urlsafe(24)
        self.proc: Optional[subprocess.Popen] = None
        self.guard: Optional[subprocess.Popen] = None
        self._caffeinate: Optional[subprocess.Popen] = None
        self._log_fh = None
        self._external_lock = gpu_lock is not None
        self.gpu_lock = gpu_lock if gpu_lock is not None else AtomicGPULock()
        self.state_dir = runtime_state_dir(self.gpu_lock.lock_path)

    def _resolved_draft_model(self) -> Optional[Path]:
        if not spec_needs_draft_model(self.spec_type):
            return None
        return self.spec_draft_model if self.spec_draft_model is not None else DRAFT_MODEL_PATH

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def build_cmd(self) -> List[str]:
        cmd = [
            str(LLAMA_SERVER_BIN),
            "--model",
            str(MODEL_PATH),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--api-key",
            self.api_key,
            "--no-webui",
            "--jinja",
            "--ctx-size",
            str(self.ctx_size),
            "--n-gpu-layers",
            "999999",
            "--n-cpu-moe",
            "0",
            "--flash-attn",
            "on",
            "--kv-offload",
            "--load-mode",
            "mmap",
            "--lazy-mode",
            self.lazy_mode,
            "--threads",
            str(self.threads),
            "--parallel",
            str(self.parallel),
            "--cache-type-k",
            self.kv_type,
            "--cache-type-v",
            self.kv_type,
            "--ctx-checkpoints",
            str(self.ctx_checkpoints),
            "--batch-size",
            "2048",
            "--ubatch-size",
            "512",
        ]
        if self.kv_unified:
            cmd.append("--kv-unified")
        if not self.cache_idle_slots:
            cmd.append("--no-cache-idle-slots")
        if self.checkpoint_min_step is not None:
            cmd.extend(["--checkpoint-min-step", str(self.checkpoint_min_step)])
        if self.no_mmproj:
            cmd.append("--no-mmproj")
        else:
            cmd.extend(["--mmproj", str(MMPROJ_PATH)])
        if self.cpu_ple:
            cmd.extend(["-ot", "per_layer_token_embd=CPU"])
        if self.ple_path is not None:
            cmd.extend(["--ple", str(self.ple_path)])
        if self.prio is not None:
            cmd.extend(["--prio", str(self.prio), "--prio-batch", str(self.prio)])
        if self.slot_save_path is not None:
            cmd.extend(["--slot-save-path", str(self.slot_save_path)])
        if self.log_verbosity is not None:
            cmd.extend(["--log-verbosity", str(self.log_verbosity)])
        if self.spec_type and self.spec_type.lower() != "none":
            cmd.extend(["--spec-type", self.spec_type])
            draft = self._resolved_draft_model()
            if draft is not None:
                cmd.extend(["--spec-draft-model", str(draft)])
                if self.spec_draft_ngl is not None:
                    cmd.extend(["--spec-draft-ngl", str(self.spec_draft_ngl)])
                if self.prio is not None:
                    cmd.extend(["--spec-draft-prio", str(self.prio)])
            if self.spec_draft_n_max is not None:
                cmd.extend(["--spec-draft-n-max", str(self.spec_draft_n_max)])
            if self.spec_draft_p_min is not None:
                cmd.extend(["--spec-draft-p-min", str(self.spec_draft_p_min)])
        cmd.extend(self.extra_args)
        return cmd

    def __enter__(self) -> "IsolatedLlamaServer":
        if self._external_lock:
            if not self.gpu_lock.held:
                raise RuntimeError("EXTERNAL GPU LOCK NOT HELD: pass an active LMStudioCoordinator.gpu_lock")
        else:
            self.gpu_lock.acquire(owner_tag="IsolatedLlamaServer")

        try:
            reclaim_orphaned_server(self.state_dir, self.gpu_lock.log)
            existing = find_qwen4_servers(include_raw_command=False)
            if existing:
                self.gpu_lock.log("abort_double_load", {"existing": existing})
                raise RuntimeError(
                    f"ANTI-DOUBLE-LOAD LOCK: Found running Qwen4 server(s): {existing}. "
                    "Unload existing model before starting isolated server."
                )
            hint = " (set the path in configs/runtime.local.json; see configs/runtime.example.json)"
            if not LLAMA_SERVER_BIN.exists():
                raise FileNotFoundError(f"llama-server not found: {LLAMA_SERVER_BIN}{hint}")
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"Model not found: {MODEL_PATH}{hint}")
            if self.vision_enabled and not MMPROJ_PATH.exists():
                raise FileNotFoundError(f"Vision projector not found: {MMPROJ_PATH}{hint}")
            draft = self._resolved_draft_model()
            if draft is not None and not draft.exists():
                raise FileNotFoundError(f"Speculative draft model not found: {draft}{hint}")
            if self.slot_save_path is not None:
                self.slot_save_path.mkdir(mode=0o700, parents=True, exist_ok=True)

            cmd = self.build_cmd()
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log_fh = open(self.log_path, "w", encoding="utf-8")
                stderr_dest = self._log_fh
                stdout_dest = self._log_fh
            else:
                stderr_dest = subprocess.DEVNULL
                stdout_dest = subprocess.DEVNULL

            self.proc = subprocess.Popen(cmd, stdout=stdout_dest, stderr=stderr_dest, start_new_session=True)
            _write_json_atomic(self.state_dir / "server.json",
                               {"pid": self.proc.pid, "port": self.port, "owner_pid": os.getpid(),
                                "tx_id": self.gpu_lock.tx_id, "started": time.time()})
            self._start_guard()
            self._start_caffeinate()
            self._wait_ready(timeout=120.0)
            snap = self.watchdog.check(self.proc.pid)
            self.gpu_lock.log(
                "server_started",
                {
                    "server_pid": self.proc.pid,
                    "port": self.port,
                    "parallel": self.parallel,
                    "kv_type": self.kv_type,
                    "ctx_size": self.ctx_size,
                    "free_pct": snap.free_pct,
                    "rss_gib": round(snap.server_rss_gib, 3) if snap.server_rss_gib is not None else None,
                },
            )
            return self
        except Exception:
            self.stop()
            raise

    def _start_guard(self) -> None:
        """A watcher in its own session that stops this server if our process dies without cleaning up."""
        self.guard = subprocess.Popen(
            [sys.executable, "-I", "-c", _GUARD_CODE, str(self.proc.pid), str(self.port)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, close_fds=True,
        )
        self.gpu_lock.log("guard_started", {"guard_pid": self.guard.pid, "server_pid": self.proc.pid})

    def _start_caffeinate(self) -> None:
        """Prevent macOS idle sleep while llama-server is alive; tied to server PID via `-w`."""
        if not self.prevent_sleep or sys.platform != "darwin" or self.proc is None:
            return
        exe = shutil.which("caffeinate")
        if not exe:
            return
        try:
            self._caffeinate = subprocess.Popen(
                [exe, "-i", "-w", str(self.proc.pid)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                close_fds=True,
            )
        except Exception:
            self._caffeinate = None

    def _stop_caffeinate(self) -> None:
        proc, self._caffeinate = self._caffeinate, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _stop_guard(self) -> None:
        guard, self.guard = self.guard, None
        if guard is None:
            return
        try:
            if guard.stdin is not None:
                guard.stdin.close()
            guard.wait(timeout=25)
        except Exception:
            try:
                guard.kill()
                guard.wait(timeout=5)
            except Exception:
                pass

    def _wait_ready(self, timeout: float = 120.0) -> None:
        deadline = time.monotonic() + timeout
        req = urllib.request.Request(self.base_url + "/health", headers=self.headers)
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited prematurely with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(req, timeout=3) as r:
                    data = json.load(r)
                    if data.get("status") == "ok":
                        return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"llama-server failed to become ready within {timeout}s")

    def stop(self) -> None:
        server_pid: Optional[int] = None
        stop_err: Optional[Exception] = None
        try:
            if self.proc is not None:
                server_pid = self.proc.pid
                if self.proc.poll() is None:
                    try:
                        os.killpg(server_pid, signal.SIGTERM)
                        self.proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(server_pid, signal.SIGKILL)
                        except Exception:
                            self.proc.kill()
                        self.proc.wait(timeout=5)
                    except Exception:
                        try:
                            self.proc.kill()
                            self.proc.wait(timeout=5)
                        except Exception:
                            pass

                # Explicitly verify PID is truly dead and absent from process table
                v_deadline = time.monotonic() + 10.0
                while time.monotonic() < v_deadline:
                    still_in_ps = any(p["pid"] == server_pid for p in find_qwen4_servers(include_raw_command=False))
                    if not _pid_alive(server_pid) and not still_in_ps:
                        break
                    time.sleep(0.3)
                else:
                    self.gpu_lock.log("manual_intervention_required", {"phase": "stop_verify_dead", "server_pid": server_pid})
                    stop_err = RuntimeError(
                        f"MANUAL_INTERVENTION_SAFE_STOP: Isolated llama-server PID {server_pid} refused to exit cleanly."
                    )
                if stop_err is None:
                    self.gpu_lock.log("server_stopped_verified", {"server_pid": server_pid})
                    (self.state_dir / "server.json").unlink(missing_ok=True)
            self.proc = None
        finally:
            self._stop_caffeinate()
            self._stop_guard()
            if self._log_fh is not None:
                try:
                    self._log_fh.close()
                except Exception:
                    pass
                self._log_fh = None
            if not self._external_lock:
                self.gpu_lock.release()
        if stop_err is not None:
            raise stop_err

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
        time.sleep(1.5)

    def post_json(self, path: str, payload: dict, timeout: float = 300.0) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=self.headers,
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
