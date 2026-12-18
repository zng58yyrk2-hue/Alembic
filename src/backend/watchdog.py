"""Hardened fail-closed hardware, memory, swap, and live background monitor for MacBook Air M5 32GB.
Addresses Codex High #4: fail-closed parsing, live periodic monitoring during streaming, no credential leaks."""
from __future__ import annotations

import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import List, Optional


_RESUME_GAP_S = 300.0
_RESUME_MIN_FREE_PCT = 15
_FAST_SWAPOUT_MIB_S = 16.0

# One memory rule for the workbench and every benchmark script (rules audit 2026-12-12,
# docs/RULES_AUDIT_20261212.md). Low "free %" alone is normal on macOS; paging to disk is the real danger.
# Evidence from the logs: all 3 free-% aborts so far (5-7% free) already had 0.4-1.9 GB of swap, while the
# 16 runs stopped at 9-11% by stricter ad-hoc rules (12-10 arena "warn level", 12-12 "<10%") had 0 swap.
# So: below SWAPPING_FREE_PCT stop only while pages are being swapped out; below HARD_FLOOR_FREE_PCT stop anyway.
# Both numbers are provisional (from 19 logged cases, not a sweep); re-check them in roadmap stage 1.5.7.
SWAPPING_FREE_PCT = 8
HARD_FLOOR_FREE_PCT = 6
MAX_SWAP_USED_MIB = 4096.0      # 12-08 overnight: the real 8 GB prompt-cache bug crossed this; kept.
MAX_SWAP_DELTA_MIB = 3072.0
LOAD_SETTLE_S = 45.0           # 12-12: model load pages out other apps once (~450 MiB in 3 s), then flat.
PRESSURE_CRITICAL = 4           # kern.memorystatus_vm_pressure_level; 2 ("warn") is routine under load.


def memory_stop_reason(free_pct: int, *, swapping: bool, pressure_level: Optional[int] = None,
                       swapping_free_pct: int = SWAPPING_FREE_PCT,
                       hard_floor_pct: int = HARD_FLOOR_FREE_PCT) -> Optional[str]:
    """The shared free-memory verdict: None when it is safe to go on, else a short reason."""
    if free_pct < hard_floor_pct:
        return f"free_pct={free_pct}% < {hard_floor_pct}% hard floor"
    if free_pct < swapping_free_pct and swapping:
        return f"free_pct={free_pct}% < {swapping_free_pct}% while swapping"
    if pressure_level is not None and pressure_level >= PRESSURE_CRITICAL:
        return f"kernel memory pressure critical (level {pressure_level})"
    return None


def standard_watchdog(settle_s: float = LOAD_SETTLE_S) -> "SafetyWatchdog":
    """The guard every model run uses, so a configuration is judged the same in the workbench and in benchmarks.

    Create it right before the model loads: for settle_s the one-off load page-out counts as neither
    "swapping" nor "sustained swap growth". The hard floor and the swap capacity limits apply throughout."""
    return SafetyWatchdog(min_free_pct=SWAPPING_FREE_PCT, max_swap_used_mib=MAX_SWAP_USED_MIB,
                          max_swap_delta_mib=MAX_SWAP_DELTA_MIB, hard_floor_pct=HARD_FLOOR_FREE_PCT,
                          settle_s=settle_s)


def other_apps_memory(limit: int = 8) -> List[dict]:
    """Largest apps by resident memory (model server excluded), so a benchmark can record what else was running.
    RSS overcounts shared pages, so this is a comparison aid, not an exact budget."""
    try:
        out = subprocess.run(["ps", "-axo", "rss=,comm="], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return []
    totals: dict = {}
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        name = parts[1].rsplit("/", 1)[-1]
        app = re.split(r" Helper\b| \(", name)[0].strip() or name
        if app == "llama-server":
            continue
        totals[app] = totals.get(app, 0) + int(parts[0])
    top = sorted(totals.items(), key=lambda kv: kv[1], reverse=True)[:limit]
    return [{"app": app, "rss_gib": round(kib / 1048576, 2)} for app, kib in top]


@dataclass
class MemorySnapshot:
    timestamp: float
    free_pct: int
    swap_used_mib: float
    swap_total_mib: float
    server_rss_gib: Optional[float]
    raw_pressure: str
    raw_swap: str

    page_size: int = 0
    compressor_pages: int = 0
    swapout_pages: int = 0
    swapout_mib_s: Optional[float] = None
    sampled_monotonic: float = 0.0
    pressure_level: Optional[int] = None     # kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical
    compressions: Optional[int] = None       # vm_stat "Compressions" counter (pages)
    compress_mib_s: Optional[float] = None   # pages pushed into the compressor per second, as MiB/s

    def gear_reading(self, monotonic_now: float):
        """(free %, time, extras) for the scheduler's MemoryGovernor."""
        return (self.free_pct, monotonic_now, {"level": self.pressure_level, "swapout_mib_s": self.swapout_mib_s,
                                               "compress_mib_s": self.compress_mib_s})

    @property
    def compressed_mib(self):
        return self.compressor_pages * self.page_size / (1024 ** 2)

    def to_dict(self) -> dict:
        return {
            "timestamp": round(self.timestamp, 3),
            "free_pct": self.free_pct,
            "swap_used_mib": round(self.swap_used_mib, 2),
            "swap_total_mib": round(self.swap_total_mib, 2),
            "server_rss_gib": round(self.server_rss_gib, 3) if self.server_rss_gib is not None else None,
            "raw_pressure": self.raw_pressure,
            "raw_swap": self.raw_swap,
            "page_size": self.page_size, "compressor_pages": self.compressor_pages,
            "compressed_mib": round(self.compressed_mib, 2), "swapout_pages": self.swapout_pages,
            "swapout_mib_s": self.swapout_mib_s,
            "pressure_level": self.pressure_level, "compress_mib_s": self.compress_mib_s,
        }


def _redact_api_key(cmd: str) -> str:
    return re.sub(r"(--api-key\s+)\S+", r"\1[REDACTED]", cmd)


def find_qwen4_servers(*, include_raw_command: bool = False) -> List[dict]:
    """Return list of running llama-server processes loading Qwen4-35B-A3B (redacting API keys by default)."""
    out = subprocess.check_output(["ps", "-axo", "pid=,rss=,command="], text=True)
    found = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid_s, rss_s, cmd = parts
        if "/llama-server " in cmd and "Qwen4-35B-A3B" in cmd and "/bin/zsh -c" not in cmd:
            item = {
                "pid": int(pid_s),
                "rss_gib": round(int(rss_s) / (1024.0 * 1024.0), 3),
                "command_redacted": _redact_api_key(cmd),
            }
            if include_raw_command:
                item["command"] = cmd
            found.append(item)
    return found


def _parse_mib(val_str: str, unit: str) -> float:
    val = float(val_str)
    u = unit.upper()
    if u.startswith("G"):
        return val * 1024.0
    if u.startswith("K"):
        return val / 1024.0
    return val


def parse_vm_stat(raw: str):
    size = re.findall(r"page size of (\d+) bytes", raw)
    def counter(label):
        matches = re.findall(r"^" + re.escape(label) + r":[ \t]*(\d+)\.?[ \t]*$", raw, re.M)
        if len(matches) != 1:
            raise RuntimeError(f"WATCHDOG_PARSE_FAIL_CLOSED: invalid vm_stat {label}")
        return int(matches[0])
    if len(size) != 1 or int(size[0]) <= 0:
        raise RuntimeError("WATCHDOG_PARSE_FAIL_CLOSED: invalid vm_stat page size")
    return int(size[0]), counter("Pages occupied by compressor"), counter("Swapouts")


def read_pressure_level() -> Optional[int]:
    """The kernel's own memory-pressure level (1 normal, 2 warn, 4 critical), or None if unreadable.
    Informational for the scheduler's gears only; the fail-closed guards above do not depend on it."""
    try:
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True,
                             text=True, timeout=5).stdout.strip()
        return int(out) if out.isdigit() else None
    except Exception:
        return None


def capture_memory_snapshot(server_pid: Optional[int] = None) -> MemorySnapshot:
    """Fail-closed memory & swap telemetry capture."""
    now = time.time()
    raw_swap = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5).strip()
    m_tot = re.search(r"total\s*=\s*([0-9.]+)([KMG])", raw_swap)
    m_used = re.search(r"used\s*=\s*([0-9.]+)([KMG])", raw_swap)
    if not m_tot or not m_used:
        raise RuntimeError(f"WATCHDOG_PARSE_FAIL_CLOSED: cannot parse vm.swapusage: {raw_swap!r}")
    swap_total = _parse_mib(m_tot.group(1), m_tot.group(2))
    swap_used = _parse_mib(m_used.group(1), m_used.group(2))

    raw_p_full = subprocess.check_output(["memory_pressure"], text=True, timeout=5).strip()
    raw_pressure = raw_p_full.splitlines()[-1] if raw_p_full else ""
    m_free = re.search(r"(\d+)%", raw_pressure)
    if not m_free:
        raise RuntimeError(f"WATCHDOG_PARSE_FAIL_CLOSED: cannot parse memory_pressure: {raw_pressure!r}")
    free_pct = int(m_free.group(1))

    rss_gib = None
    if server_pid is not None:
        proc = subprocess.run(["ps", "-p", str(server_pid), "-o", "rss="], capture_output=True, text=True, timeout=5)
        txt = proc.stdout.strip()
        if txt.isdigit():
            rss_gib = int(txt) / (1024.0 * 1024.0)

    raw_vm = subprocess.check_output(["vm_stat"], text=True, timeout=5)
    page_size, compressed, swapouts = parse_vm_stat(raw_vm)
    m_comp = re.findall(r"^Compressions:[ \t]*(\d+)\.?[ \t]*$", raw_vm, re.M)
    return MemorySnapshot(
        pressure_level=read_pressure_level(), compressions=int(m_comp[0]) if len(m_comp) == 1 else None,
        sampled_monotonic=time.monotonic(), page_size=page_size, compressor_pages=compressed,
        swapout_pages=swapouts, timestamp=now,
        free_pct=free_pct,
        swap_used_mib=swap_used,
        swap_total_mib=swap_total,
        server_rss_gib=rss_gib,
        raw_pressure=raw_pressure,
        raw_swap=raw_swap,
    )


class SafetyWatchdog:
    """Enforces 32GB unified memory and swap guardrails (fail-closed)."""

    def __init__(
        self,
        min_free_pct: int = 5,
        max_swap_used_mib: float = 4096.0,
        max_swap_delta_mib: float = 3072.0,
        hard_floor_pct: Optional[int] = None,
        settle_s: float = 0.0,
    ) -> None:
        # Below min_free_pct the run stops only while swapping; below hard_floor_pct it stops anyway.
        # Without hard_floor_pct the two are equal, which keeps the old "below min_free_pct" behaviour.
        self.min_free_pct = min_free_pct
        self.hard_floor_pct = min_free_pct if hard_floor_pct is None else min(hard_floor_pct, min_free_pct)
        self.max_swap_used_mib = max_swap_used_mib
        self.max_swap_delta_mib = max_swap_delta_mib
        self.baseline = capture_memory_snapshot()
        self.previous = self.baseline
        # Loading the model makes macOS page out idle memory of other apps once (12-12: ~450 MiB in 3 s,
        # then flat). During this window that burst counts neither as "swapping" for the free-% rule nor as
        # sustained swap growth; the hard floor and the swap capacity limits still apply. Real thrashing is caught at the first two polls after it.
        self._settle_until = self.baseline.sampled_monotonic + settle_s
        self._resume_pending = False
        self._paging_growth = False
        self.lock = threading.Lock()

    def check(self, server_pid: Optional[int] = None) -> MemorySnapshot:
        with self.lock:
            snap = capture_memory_snapshot(server_pid)
            previous = self.previous
            delta = snap.sampled_monotonic - previous.sampled_monotonic
            swapout_pages = snap.swapout_pages - previous.swapout_pages
            if delta <= 0 or swapout_pages < 0 or snap.page_size != previous.page_size:
                raise RuntimeError("WATCHDOG_PARSE_FAIL_CLOSED: inconsistent vm_stat samples")
            swapout_mib = swapout_pages * snap.page_size / 1024**2
            snap.swapout_mib_s = swapout_mib / delta
            if snap.compressions is not None and previous.compressions is not None \
                    and snap.compressions >= previous.compressions:
                snap.compress_mib_s = (snap.compressions - previous.compressions) * snap.page_size / 1024**2 / delta
            settled = snap.sampled_monotonic >= self._settle_until
            reason = memory_stop_reason(snap.free_pct, swapping=swapout_pages > 0 and settled,
                                        swapping_free_pct=self.min_free_pct, hard_floor_pct=self.hard_floor_pct)
            if reason:
                raise RuntimeError(
                    f"SAFETY ABORT: memory_pressure {reason} "
                    f"(rss={snap.server_rss_gib} GiB, swap={snap.swap_used_mib:.1f} MiB)"
                )

            swap_delta = snap.swap_used_mib - self.baseline.swap_used_mib
            gap = max(delta, snap.timestamp - previous.timestamp)
            paging_growth = (gap < _RESUME_GAP_S and snap.swapout_mib_s >= _FAST_SWAPOUT_MIB_S
                             and snap.swap_used_mib > previous.swap_used_mib
                             and settled)
            if paging_growth and self._paging_growth:
                raise RuntimeError(f"SAFETY ABORT: sustained swap growth ({snap.swapout_mib_s:.1f} MiB/s swapouts)")
            healthy = snap.free_pct >= max(self.min_free_pct, _RESUME_MIN_FREE_PCT)
            within_relative_limit = swap_delta <= self.max_swap_delta_mib
            if snap.swap_used_mib <= self.max_swap_used_mib:
                if self._resume_pending:
                    self._resume_pending = False
                    # Confirm stability at normal polling cadence before moving the baseline.
                    if (healthy and gap < _RESUME_GAP_S and swapout_pages == 0
                            and snap.swap_used_mib <= previous.swap_used_mib):
                        self.baseline = snap
                        within_relative_limit = True
                elif (not within_relative_limit and healthy and gap >= _RESUME_GAP_S
                      and swapout_mib / gap <= _FAST_SWAPOUT_MIB_S):
                    # A stale sample can include hours of paging. Allow exactly one fresh poll.
                    self._resume_pending = True
                    within_relative_limit = True
            if snap.swap_used_mib > self.max_swap_used_mib or not within_relative_limit:
                raise RuntimeError(
                    f"SAFETY ABORT: swap_used={snap.swap_used_mib:.1f} MiB (delta={swap_delta:.1f} MiB) "
                    f"exceeded guardrails ({self.max_swap_used_mib}/{self.max_swap_delta_mib} MiB)"
                )
            self.previous = snap
            self._paging_growth = paging_growth
            return snap


class LiveResourceMonitor:
    """Background daemon polling SafetyWatchdog every interval_s during active long-running inference.
    Sets abort_event immediately upon any guardrail violation or telemetry parse failure."""

    def __init__(self, watchdog: SafetyWatchdog, server_pid: Optional[int] = None, interval_s: float = 5.0) -> None:
        self.watchdog = watchdog
        self.server_pid = server_pid
        self.interval_s = interval_s
        self.abort_event = threading.Event()
        self.last_error: Optional[str] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples = deque(maxlen=512)
        self._sample_lock = threading.Lock()

    def drain_samples(self):
        with self._sample_lock:
            samples = list(self._samples)
            self._samples.clear()
        return samples

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                sample = self.watchdog.check(self.server_pid)
                with self._sample_lock:
                    self._samples.append(sample)
            except Exception as exc:
                self.last_error = str(exc)
                self.abort_event.set()
                return

    def __enter__(self) -> "LiveResourceMonitor":
        self._stop.clear()
        self.abort_event.clear()
        self.last_error = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
