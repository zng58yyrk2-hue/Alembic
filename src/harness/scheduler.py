"""One scheduler for every model call in the process (Phase 2-4): slots, a token ledger, memory gears.

llama-server runs N slots that share one context pool (``--kv-unified``). Every call from every session asks
the scheduler for a lease first:

* Slots. An Ultra coordinator may *reserve* a slot for the whole run, so the sub-agents never land on it and
  its cached prompt survives each wave (proposal R5). Other calls take a free unreserved slot, preferring the
  one the same agent used last. A transient call borrows a shared slot without taking over its affinity.
  The slot is passed as ``id_slot``.
* Ledger. Each lease books its estimated prompt plus typical output room under ``ctx_total * headroom``.
  Admission also checks that the pool can absorb the largest remaining output allowance beyond those bookings.
  The server owns the physical pool and per-request output limit.
* Memory gears (proposal R3, revised). The KV pool is allocated once at server start (``--kv-unified``), so a
  call in flight costs almost no extra memory: low "free %" alone is normal on macOS and is not a reason to
  serialise. Gears follow signs that memory is actually short instead:
    - kernel pressure level critical                          -> no new calls start
    - free memory under 8% (where the watchdog starts to stop on swapping) -> at most 1 call in flight
    - the system is paging (swapouts, or heavy compression)   -> at most 2 calls in flight
    - otherwise (the kernel's sticky "warn" level included)   -> all slots
  Gears only gate NEW calls - running ones are never interrupted (the hard watchdog abort still stops
  everything). Shifting down is immediate; shifting up is one gear per two consecutive fresh samples that
  allow it (leaving the low-memory gear needs 11%). A missing or stale sample counts as "no new calls".

Waiting is by priority and then FIFO, with aging so lower priorities can reach the front.
Waiting honours the caller's cancel event and is reported through ``on_event``.
"""
from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..core.deepconf import TrajectoryResult

GEARS: Tuple[Tuple[str, Optional[int]], ...] = (
    ("", None), ("system is paging memory", 2), ("free memory under 10%", 1), ("memory pressure critical", 0))
# 12-08: 10%. 12-12 rules audit: runs at 9-11% free showed no swapping, so the one-call gear starts at 8%, the
# same line where the watchdog begins to watch for swapping (src/backend/watchdog.py SWAPPING_FREE_PCT).
LOW_FREE_PCT = 8
UPSHIFT_MARGIN = 3
PAGING_SWAPOUT_MIB_S = 1.0     # any sustained swapping
PAGING_COMPRESS_MIB_S = 32.0   # pages pushed into the compressor; idle Macs sit near 0
PRESSURE_CRITICAL = 4
STALE_S = 15.0
OUTPUT_RESERVE = 8192
PRIORITY = {"quick": 0, "solo": 1, "main": 1, "sub": 2}
PRIORITY_AGING_S = 8.0
QUICK_YIELD_S = 3.0
HEAVY_PROMPT_TOKENS = 16384


class MemoryGovernor:
    """Turns memory samples into a cap on calls in flight. ``sample`` returns the latest reading or None:
    (free_pct, monotonic time) or (free_pct, monotonic time, extras) where extras may hold ``level`` (the
    kernel pressure level), ``swapout_mib_s`` and ``compress_mib_s``. Missing extras count as "not seen"."""

    def __init__(self, sample: Callable[[], Optional[tuple]], *, stale_s: float = STALE_S,
                 model_state: Optional[Callable[[], Tuple[bool, int]]] = None) -> None:
        self.sample = sample
        self.stale_s = stale_s
        self.model_state = model_state
        self._model_state: Optional[Tuple[bool, int]] = None
        self._reset()

    def _reset(self) -> None:
        self.gear: Optional[int] = None  # set directly by the first fresh sample
        self._up_votes = 0
        self._last_seen: Optional[float] = None

    def _sync_model(self) -> bool:
        if self.model_state is None:
            return True
        state = self.model_state()
        if state != self._model_state:
            self._model_state = state
            self._reset()
        return state[0]

    def status_gear(self) -> Optional[int]:
        if not self._sync_model():
            return None
        cap, _ = self._limit(online=True)
        return next(i for i, (_, ceiling) in enumerate(GEARS) if ceiling == cap)

    @staticmethod
    def _gear_for(free: int, extras: Dict[str, Any], *, margin: int = 0) -> int:
        if extras.get("level") == PRESSURE_CRITICAL:
            return 3
        if free < LOW_FREE_PCT + margin:
            return 2
        if (extras.get("swapout_mib_s") or 0) >= PAGING_SWAPOUT_MIB_S \
                or (extras.get("compress_mib_s") or 0) >= PAGING_COMPRESS_MIB_S:
            return 1
        return 0

    def limit(self) -> Tuple[Optional[int], str]:
        """(max calls in flight or None for no cap, reason). The reason carries no live numbers, so a waiting
        call is announced once per cause rather than on every sample."""
        return self._limit(self._sync_model())

    def _limit(self, online: bool) -> Tuple[Optional[int], str]:
        reading = self.sample()
        if reading is None or time.monotonic() - reading[1] > self.stale_s:
            return 0, "no fresh memory reading"
        free, taken = reading[0], reading[1]
        extras = reading[2] if len(reading) > 2 and isinstance(reading[2], dict) else {}
        target = self._gear_for(free, extras)
        if not online:  # allow the existing startup memory check without inheriting its gear
            why, cap = GEARS[target]
            return cap, why or "memory ok"
        if self.gear is None:
            self.gear = target
        elif target > self.gear:  # worse: shift down at once
            self.gear, self._up_votes = target, 0
        elif target < self.gear:  # better: shift up one gear after two clear samples
            clear = self._gear_for(free, extras, margin=UPSHIFT_MARGIN) < self.gear
            if clear and taken != self._last_seen:
                self._up_votes += 1
                if self._up_votes >= 2:
                    self.gear, self._up_votes = self.gear - 1, 0
            elif not clear:
                self._up_votes = 0
        else:
            self._up_votes = 0
        self._last_seen = taken
        why, cap = GEARS[self.gear]
        return cap, why or "memory ok"


@dataclass
class Lease:
    slot: int
    tokens: int
    key: str
    kind: str
    granted_at: float = field(default_factory=time.monotonic)
    extra_output: int = 0
    transient: bool = False


@dataclass
class _SlotUse:
    key: str
    last_used: float
    claimed: bool = True
    warm: bool = True


@dataclass
class _Waiter:
    ticket: int
    key: str
    kind: str
    queued_at: float
    heavy_sub: bool
    transient: bool

    def yields_to_quick(self, now: float, quick_present: bool) -> bool:
        return self.heavy_sub and quick_present and now - self.queued_at < QUICK_YIELD_S

    def priority(self, now: float) -> int:
        return max(0, PRIORITY.get(self.kind, 1) - int((now - self.queued_at) / PRIORITY_AGING_S))


class SlotScheduler:
    def __init__(self, n_slots: int, ctx_total: int, *, governor: Optional[MemoryGovernor] = None,
                 headroom: float = 0.9, pin_slots: bool = True,
                 on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None) -> None:
        if n_slots < 1 or ctx_total < 1:
            raise ValueError("n_slots and ctx_total must be positive")
        self.n_slots, self.ctx_total = n_slots, ctx_total
        self._headroom = headroom
        self.budget = int(ctx_total * headroom)
        self.governor = governor
        self.pin_slots = pin_slots
        self.on_event = on_event or (lambda kind, data: None)
        self._cond = threading.Condition()
        self._active: Dict[int, Lease] = {}
        self._reserved: Dict[int, str] = {}  # slot -> owner key
        self._last_use: Dict[int, _SlotUse] = {}
        self._queue: List[_Waiter] = []
        self._ticket = itertools.count()

    # ------------------------------------------------------------------ reservations (Ultra coordinators)
    def reserve(self, owner: str, *, allow_shared: bool = False) -> Optional[int]:
        with self._cond:
            for slot, key in self._reserved.items():
                if key == owner:
                    return slot
            free = [s for s in range(self.n_slots) if s not in self._reserved]
            if len(free) <= 1:
                if allow_shared:
                    self.on_event("slot_shared", {"owner": owner, "reason": "the last slot must stay shared"})
                    return None
                raise RuntimeError("no slot can be reserved: at least one must stay shared")
            idle = [slot for slot in free if slot not in self._active]
            slot = self._preferred_slot(owner, idle or free)
            self._reserved[slot] = owner
            self.on_event("slot_reserved", {"owner": owner, "slot": slot})
            return slot

    def release_reservation(self, owner: str) -> None:
        with self._cond:
            for slot, key in list(self._reserved.items()):
                if key == owner:
                    del self._reserved[slot]
                    self.on_event("slot_unreserved", {"owner": owner, "slot": slot})
            self._cond.notify_all()

    def release_session(self, session_id: str) -> None:
        """Make a completed run's slots available without forgetting whose prefix might still be warm."""
        with self._cond:
            for use in self._last_use.values():
                if use.key.partition(":")[0] == session_id:
                    use.claimed = False
            self._cond.notify_all()

    def reconfigure(self, n_slots: int, ctx_total: int) -> None:
        """Update slot count and context budget when switching engine profiles while idle."""
        if n_slots < 1 or ctx_total < 1:
            raise ValueError("n_slots and ctx_total must be positive")
        with self._cond:
            if self._active or self._reserved or self._queue:
                raise RuntimeError("cannot reconfigure scheduler while calls are active or queued")
            self.n_slots = int(n_slots)
            self.ctx_total = int(ctx_total)
            self.budget = int(self.ctx_total * self._headroom)
            self._last_use.clear()
            self._cond.notify_all()

    def snapshot(self) -> Dict[str, Any]:
        with self._cond:
            return {"slots": self.n_slots, "busy": sorted(self._active), "reserved": dict(self._reserved),
                    "booked_tokens": sum(l.tokens for l in self._active.values()), "budget_tokens": self.budget,
                    "waiting": len(self._queue),
                    "gear": None if self.governor is None else self.governor.status_gear()}

    # ------------------------------------------------------------------ leases
    def _pick_slot(self, key: str, *, transient: bool = False) -> Optional[int]:
        owned = [s for s, k in self._reserved.items() if k == key and not transient]
        if owned:
            return owned[0] if owned[0] not in self._active else None
        free = [s for s in range(self.n_slots) if s not in self._active and s not in self._reserved]
        if not free:
            return None
        return self._preferred_slot(key, free, transient=transient)

    def _preferred_slot(self, key: str, free: List[int], *, transient: bool = False) -> int:
        def order(slot: int) -> Tuple[int, float, int]:
            use = self._last_use.get(slot)
            if use is None:
                return 2, -float("inf"), slot
            if not transient and use.key == key:
                return (0 if use.warm else 1), -use.last_used, slot
            if transient and not use.warm:
                return 2, use.last_used, slot
            return (4 if use.claimed else 3), use.last_used, slot

        return min(free, key=order)

    def acquire(self, key: str, tokens: int, *, kind: str = "agent",
                cancel: Optional[threading.Event] = None, deadline: Optional[float] = None, poll_s: float = 0.25,
                prompt_tokens: int = 0, extra_output: int = 0, transient: bool = False) -> Optional[Lease]:
        """Block until the queue, token ledger and memory gear admit the call; None if cancelled."""
        tokens = max(1, int(tokens))
        if tokens > self.budget or tokens + extra_output > self.ctx_total:
            raise ValueError("call exceeds the entire scheduler context budget")
        announced: set = set()
        with self._cond:
            waiter = _Waiter(next(self._ticket), key, kind, time.monotonic(),
                             heavy_sub=kind == "sub" and prompt_tokens > HEAVY_PROMPT_TOKENS, transient=transient)
            self._queue.append(waiter)
            try:
                while True:
                    now = time.monotonic()
                    if (cancel is not None and cancel.is_set()) or (deadline is not None and now >= deadline):
                        return None
                    slot = self._pick_slot(key, transient=transient)
                    quick_present = (any(call.kind == "quick" for call in self._active.values())
                                     or any(other.kind == "quick" for other in self._queue))
                    place = (waiter.priority(now), waiter.ticket)
                    reason = None
                    if slot is None:
                        reason = "all usable slots busy"
                    elif waiter.yields_to_quick(now, quick_present):
                        reason = "waiting briefly for quick chat"
                    elif any((other.priority(now), other.ticket) < place
                             and not other.yields_to_quick(now, quick_present)
                             and self._pick_slot(other.key, transient=other.transient) is not None
                             for other in self._queue):
                        reason = "queued behind higher priority or earlier calls"
                    if reason is None and self.governor is not None:
                        cap, why = self.governor.limit()
                        if cap is not None and len(self._active) >= cap:
                            reason = f"memory gear: {why}, at most {cap} call(s) in flight"
                    if reason is None:
                        booked = sum(l.tokens for l in self._active.values())
                        largest_extra = max((l.extra_output for l in self._active.values()), default=0)
                        overflow = max(extra_output, largest_extra)
                        if booked + tokens > self.budget:
                            reason = f"context pool busy ({booked} + {tokens} > {self.budget} tokens)"
                        elif booked + tokens + overflow > self.ctx_total:
                            reason = "context pool busy (insufficient room for a long answer)"
                    if reason is None:
                        assert slot is not None
                        lease = Lease(slot=slot, tokens=tokens, key=key, kind=kind, extra_output=extra_output,
                                      transient=transient)
                        self._active[slot] = lease
                        if not transient:
                            self._last_use[slot] = _SlotUse(key, now)
                        elif slot in self._last_use:
                            # The borrower can displace the prompt bytes. Keep the owner's seat and its timestamp.
                            self._last_use[slot].warm = False
                        self.on_event("slot_granted", {"key": key, "slot": slot, "tokens": tokens, "call_kind": kind})
                        return lease
                    if reason not in announced:  # each cause once per call, however often it flips
                        self.on_event("waiting", {"key": key, "reason": reason})
                        announced.add(reason)
                    self._cond.wait(poll_s if deadline is None else min(poll_s, max(0, deadline - time.monotonic())))
            finally:
                self._queue.remove(waiter)
                self._cond.notify_all()

    def release(self, lease: Lease) -> None:
        with self._cond:
            if self._active.get(lease.slot) is lease:
                del self._active[lease.slot]
                if not lease.transient:
                    self._last_use[lease.slot].last_used = time.monotonic()
            self._cond.notify_all()


def estimate_prompt_tokens(messages: List[Dict[str, Any]], tools: Optional[list] = None) -> int:
    """Conservative: about 3 characters per token for this tokenizer on mixed code/Chinese text."""
    chars = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            chars += sum(len(p.get("text", "")) if p.get("type") == "text" else 3000 for p in content)
        else:
            chars += len(content or "")
        chars += len(m.get("reasoning_content") or "") + len(str(m.get("tool_calls") or ""))
    chars += len(str(tools or ""))
    return chars // 3 + 64


def _sample_prompt_text(messages: List[Dict[str, Any]], limit: int = 16384) -> str:
    """Extract a bounded head+middle+tail text sample across messages for fast character-mix inspection."""
    parts: List[str] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, str) and content:
            parts.append(content)
        elif isinstance(content, list):
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
                    parts.append(p["text"])
        rc = m.get("reasoning_content")
        if isinstance(rc, str) and rc:
            parts.append(rc)
    full = "\n".join(parts)
    if len(full) <= limit:
        return full
    chunk = limit // 3
    mid = (len(full) - chunk) // 2
    return full[:chunk] + full[mid:mid + chunk] + full[-chunk:]


def prompt_token_risk(
    messages: List[Dict[str, Any]],
    tools: Optional[list] = None,
    *,
    budget: Optional[int] = None,
    threshold: Optional[int] = None,
) -> Tuple[int, bool, str]:
    """Return ``(heuristic_tokens, should_precheck_tokenize, reason)``.

    Empirical calibration on Qwen4-35B-A3B showed ``chars // 3`` underestimates dense CJK (~1.55x)
    and dense numeric JSON (~1.97x) while slightly overestimating English prose. Only prompts large
    enough to threaten ``min(budget, threshold)`` trigger an exact ``/tokenize`` round-trip.
    """
    heuristic = estimate_prompt_tokens(messages, tools)
    limits = [int(x) for x in (budget, threshold) if x is not None and int(x) > 0]
    if not limits:
        return heuristic, False, "no_limit"
    limit = min(limits)
    if heuristic < int(limit * 0.42):
        return heuristic, False, "below_floor"

    sample = _sample_prompt_text(messages)
    n = len(sample)
    if n == 0:
        return heuristic, False, "empty"
    non_ascii = 0
    dense_json = 0
    for ch in sample:
        o = ord(ch)
        if o >= 0x80:
            non_ascii += 1
        elif ch in "0123456789{}[]:,\"":
            dense_json += 1
    if (dense_json / n) >= 0.35 and heuristic >= int(limit * 0.42):
        return heuristic, True, "dense_json"
    if (non_ascii / n) >= 0.20 and heuristic >= int(limit * 0.52):
        return heuristic, True, "dense_cjk"
    return heuristic, False, "low_risk"


def resolve_prompt_tokens(
    messages: List[Dict[str, Any]],
    tools: Optional[list] = None,
    *,
    client: Any = None,
    budget: Optional[int] = None,
    threshold: Optional[int] = None,
    reasoning_effort: str = "high",
    timeout_s: float = 3.0,
    cancel_event: Optional[threading.Event] = None,
    conservative: bool = True,
) -> Tuple[int, bool, str]:
    """Return ``(tokens, used_exact_tokenize, reason)`` with fail-safe fallback to ``estimate_prompt_tokens``."""
    heuristic, should_probe, reason = prompt_token_risk(messages, tools, budget=budget, threshold=threshold)
    if not should_probe or client is None or not hasattr(client, "count_prompt_tokens"):
        return heuristic, False, reason
    exact = client.count_prompt_tokens(
        messages, tools=tools, reasoning_effort=reasoning_effort, timeout_s=timeout_s, cancel_event=cancel_event
    )
    if isinstance(exact, int) and exact > 0:
        resolved = max(heuristic, exact) if conservative else exact
        return resolved, True, f"exact:{reason}"
    return heuristic, False, f"fallback:{reason}"


def fit_turn_budget(max_tokens: int, reasoning_cap: Optional[int], answer_reserve: int, *,
                    has_tools: bool) -> Tuple[Optional[int], int]:
    reserve = min(answer_reserve, max_tokens // 2)
    if reasoning_cap is None or max_tokens < 2:
        return None, reserve
    thinking_room = max_tokens - reserve
    if has_tools:
        # The tool request holds the reserve for a retry. Also leave some room to act in the first stream.
        thinking_room -= min(256, thinking_room // 4)
    return min(reasoning_cap, thinking_room), reserve


class ScheduledClient:
    """Drop-in for DeepConfClient.generate_trajectory that goes through the scheduler first."""

    def __init__(self, scheduler: SlotScheduler, client, key: str, *, kind: str = "agent",
                 transient: bool = False) -> None:
        self.scheduler, self.client, self.key, self.kind = scheduler, client, key, kind
        self.transient = transient

    @property
    def vision_enabled(self) -> bool:
        return bool(getattr(self.client, "vision_enabled", False))

    def count_prompt_tokens(self, messages, tools=None, **kwargs) -> Optional[int]:
        if hasattr(self.client, "count_prompt_tokens"):
            return self.client.count_prompt_tokens(messages, tools=tools, **kwargs)
        return None

    def generate_trajectory(self, messages, **kwargs) -> TrajectoryResult:
        prompt, _, _ = resolve_prompt_tokens(
            messages,
            kwargs.get("tools"),
            client=self.client,
            budget=self.scheduler.budget,
            reasoning_effort=kwargs.get("reasoning_effort", "high"),
            cancel_event=kwargs.get("cancel_event"),
            conservative=True,
        )
        room = self.scheduler.budget - prompt
        if room <= 0:
            raise ValueError("estimated prompt exceeds the scheduler context budget; shorten the history")
        requested = int(kwargs.get("max_tokens", 8192))
        kwargs["max_tokens"] = min(requested, room)
        if room < requested and kwargs.get("reasoning_cap") is not None:
            cap, reserve = fit_turn_budget(room, kwargs["reasoning_cap"], kwargs.get("answer_budget_on_force", 3072),
                                           has_tools=bool(kwargs.get("tools")))
            kwargs.update(reasoning_cap=cap, answer_budget_on_force=reserve)
            if cap is None:
                kwargs["reasoning_effort"] = "off"
        output_reserve = min(kwargs["max_tokens"], OUTPUT_RESERVE)
        tokens = prompt + output_reserve
        deadline = kwargs.get("deadline_monotonic")
        lease = self.scheduler.acquire(self.key, tokens, kind=self.kind, cancel=kwargs.get("cancel_event"),
                                       deadline=deadline, prompt_tokens=prompt,
                                       extra_output=kwargs["max_tokens"] - output_reserve, transient=self.transient)
        if lease is None:
            expired = deadline is not None and time.monotonic() >= deadline
            return _cancelled(kwargs.get("branch_id", "b0"), "deadline_exceeded" if expired else "sibling_early_exit")
        try:
            if self.scheduler.pin_slots:
                kwargs["id_slot"] = lease.slot
            return self.client.generate_trajectory(messages, **kwargs)
        finally:
            self.scheduler.release(lease)


def _cancelled(branch_id: str, reason: str) -> TrajectoryResult:
    return TrajectoryResult(branch_id=branch_id, content="", reasoning="", wall_s=0.0, ttft_s=0.0, prompt_tokens=0,
                            reasoning_tokens=0, content_tokens=0, total_gen_tokens=0, finish_reason="cancelled",
                            mean_conf=0.0, min_group_conf_64=0.0, tail_conf_10pct=0.0, mean_chosen_lp=0.0,
                            pruned_early=True, prune_reason=reason, aborted=True,
                            abort_reason=reason, budget_charge_tokens=0)
