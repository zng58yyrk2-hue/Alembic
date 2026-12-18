"""Harness-native Max effort (Stage 2 / V7_TODO 4-3): bounded parallel attempts + verified synthesis.

Replaces the unguarded V6 ``ultra`` deadlock path with a harness-native design that stays inside the
shared ``SlotScheduler``, ``MemoryGovernor``, ``LiveBoard``, ``RunControl`` (Pause/Resume/Stop) and
Seatbelt sandbox:

* ``run_quick_max`` (Chat + Max): 2-3 independent parallel branches (diverse perspectives & seeds,
  strict ``reasoning_cap`` + ``enable_loop_guard=True``) -> one grounded synthesizer that writes a
  clean reply back to the Chat history.
* ``run_parallel_attempts`` (Work + Max and Ultra + Max): 2-3 independent sandboxed tool-using
  attempts in isolated ``_max/r{k}/attempt_{i}/`` scratch folders (full workspace read access, strict
  per-attempt turn/token/compaction caps) -> returns a host-compiled verification dossier so the Lead
  (``solo`` or ``main``) inspects real tool ledgers, cross-tests candidates, and produces the final
  deliverables in the workspace root.
"""
from __future__ import annotations

import dataclasses
import hashlib
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .agent_loop import (
    SOLO_SYSTEM,
    SOLO_TOOLS,
    AgentConfig,
    ExtraTool,
    RunControl,
    compact_messages,
    model_turn_usage,
    run_agent,
)
from .scheduler import estimate_prompt_tokens, resolve_prompt_tokens
from .sessions import Session
from .web_search import web_turn_prompt
from .workspace import MAX_FILES, MAX_TOTAL_BYTES, Workspace, WorkspaceError

MAX_ATTEMPTS_DEFAULT = 3
MAX_ATTEMPTS_LONG_PROMPT = 2
LONG_PROMPT_THRESHOLD = 50_000
ATTEMPT_EFFORT = "high"
ATTEMPT_TURN_MAX_TOKENS = 12288
ATTEMPT_REASONING_CAP = 3072
ATTEMPT_ANSWER_RESERVE = 4096
ATTEMPT_MAX_TURNS = 6
ATTEMPT_TOKEN_BUDGET = 14000
ATTEMPT_DEADLINE_S = 240.0
TAIL_GRACE_S = 45.0
ATTEMPT_COMPACT_TOKENS = 35000
ATTEMPT_ANSWER_CHARS = 6000
MAX_REPLICA_FILES = 120
MAX_REPLICA_BYTES = 4 * 1024 * 1024
BASE_SEEDS = (42, 143, 244)

ANGLES: Tuple[Tuple[str, str, str], ...] = (
    ("attempt_1", "Direct rigorous method",
     "Solve directly with ONE clean, rigorous method or implementation, verify it once, and stop."),
    ("attempt_2", "Independent alternative method",
     "Solve independently using ONE different method or reformulation, verify it once, and stop."),
    ("attempt_3", "Adversarial & edge-case check",
     "Solve independently with ONE focused script/test targeting boundary cases, tie-breaks, and tricky state transitions, then stop."),
)

ATTEMPT_SYSTEM = (
    "You are one of several independent solvers working in parallel in a shared offline task folder.\n"
    "- Work strictly inside your assigned scratch folder for any files you write; you may read any file in the task folder.\n"
    "- Use real tools (run_python / run_tests / check_web / check_visual) to verify your solution.\n"
    "- If your scratch scripts import sibling modules from your own scratch folder, add "
    "`sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))` or import by package path.\n"
    "- Stay fast and focused: write ONE clean script/implementation, run ONE real verification check, and reply "
    "IMMEDIATELY WITHOUT a tool call once verified. Do NOT write multiple redundant methods or extra re-proofs — "
    "sibling solvers are running independently in parallel and the Lead Judge will cross-compare all results."
)


@dataclass
class AttemptSpec:
    name: str
    agent: str
    label: str
    guidance: str
    seed: int
    owns: List[str] = field(default_factory=list)


@dataclass
class AttemptOutcome:
    spec: AttemptSpec
    status: str
    answer: str = ""
    ledger: str = ""
    turns: int = 0
    tokens: int = 0
    files: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None


class _LinkedCancelEvent:
    """Cancel event that fires when either the user cancels or the conservative tail-grace timer trims a straggler."""

    def __init__(self, parent: threading.Event, local: threading.Event) -> None:
        self._parent = parent
        self._local = local

    def is_set(self) -> bool:
        return self._parent.is_set() or self._local.is_set()

    def set(self) -> None:
        self._local.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        if self.is_set():
            return True
        if timeout is None:
            while not self.is_set():
                self._local.wait(0.05)
            return True
        end = timeout
        step = 0.05
        elapsed = 0.0
        while elapsed < end:
            if self.is_set():
                return True
            wait_s = min(step, end - elapsed)
            self._local.wait(wait_s)
            elapsed += wait_s
        return self.is_set()


class _BranchControl(RunControl):
    """Per-attempt RunControl sharing pause/resume with the parent while isolating tail-trim cancellation."""

    def __init__(self, parent: RunControl, local_cancel: threading.Event) -> None:
        super().__init__()
        self._parent = parent
        self.cancel = _LinkedCancelEvent(parent.cancel, local_cancel)  # type: ignore[assignment]
        self.require_team = parent.require_team
        self.effort = parent.effort
        self.web_search = parent.web_search
        self.fast = parent.fast

    @property
    def paused(self) -> bool:
        return self._parent.paused

    def checkpoint(self) -> bool:
        return self._parent.checkpoint()


class _TailGraceGuard:
    """Once >=2 independent attempts complete cleanly, give any lone straggler a bounded grace window to finish."""

    def __init__(self, total: int, *, grace_s: float = TAIL_GRACE_S, min_verified: int = 2) -> None:
        self.total = total
        self.grace_s = float(grace_s)
        self.min_verified = min_verified
        self.trim_event = threading.Event()
        self._lock = threading.Lock()
        self._finished = 0
        self._verified = 0
        self._timer: Optional[threading.Timer] = None

    def note_finished(self, verified: bool) -> None:
        with self._lock:
            self._finished += 1
            if verified:
                self._verified += 1
            if self._finished >= self.total:
                if self._timer is not None:
                    self._timer.cancel()
                    self._timer = None
                return
            if (self.total > self.min_verified and self._verified >= self.min_verified
                    and self._timer is None and not self.trim_event.is_set()):
                if self.grace_s <= 0:
                    self.trim_event.set()
                else:
                    timer = threading.Timer(self.grace_s, self.trim_event.set)
                    timer.daemon = True
                    self._timer = timer
                    timer.start()

    def close(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None


def _has_clean_verification(evidence: List[Dict[str, Any]]) -> bool:
    checks = [e for e in evidence if e.get("tool") not in ("read_file", "list_files", "search_files", "update_todo")]
    return bool(checks) and all(bool(e.get("ok")) for e in checks)


def _is_project_file(rel: str) -> bool:
    if rel.startswith(("_max/", "_inputs/", "_scratch/")):
        return False
    return not any(part.startswith(".") for part in rel.split("/"))


def _seed_project_replicas(workspace: Workspace, specs: List[AttemptSpec]) -> Tuple[List[str], Dict[str, str]]:
    """Copy existing project files into each Max attempt's isolated folder when they fit safely in workspace limits.

    Returns ``(seeded_rel_paths, base_sha256_by_rel)``. Empty when the workspace has no existing project files
    or when replicating would exceed safe file/byte headroom.
    """
    all_files = workspace.files()
    candidates = [(rel, size) for rel, size in all_files if _is_project_file(rel)]
    if not candidates or not specs:
        return [], {}
    total_existing_bytes = sum(size for _, size in all_files)
    replica_bytes = sum(size for _, size in candidates)
    if (len(candidates) > MAX_REPLICA_FILES
            or replica_bytes > MAX_REPLICA_BYTES
            or len(all_files) + len(candidates) * len(specs) > MAX_FILES - 40
            or total_existing_bytes + replica_bytes * len(specs) > MAX_TOTAL_BYTES - 4 * 1024 * 1024):
        return [], {}

    contents: Dict[str, str] = {}
    base_hashes: Dict[str, str] = {}
    for rel, _ in candidates:
        try:
            text = workspace.read_text(rel)
        except (WorkspaceError, UnicodeDecodeError):
            continue
        contents[rel] = text
        base_hashes[rel] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if not contents:
        return [], {}
    for spec in specs:
        prefix = spec.owns[0]
        for rel, text in contents.items():
            workspace.write_text(f"{prefix}{rel}", text)
    return sorted(contents), base_hashes


def _attempt_changed_files(workspace: Workspace, own_dir: str, base_hashes: Dict[str, str]) -> List[Dict[str, Any]]:
    """List files created or modified by an attempt (filtering out untouched seeded replica files)."""
    out: List[Dict[str, Any]] = []
    for rel, size in workspace.files():
        if not rel.startswith(own_dir):
            continue
        sub_rel = rel[len(own_dir):]
        if not base_hashes:
            out.append({"path": rel, "bytes": size})
            continue
        if sub_rel not in base_hashes:
            out.append({"path": rel, "bytes": size, "target": sub_rel, "change": "added"})
            continue
        try:
            current = hashlib.sha256(workspace.read_text(rel).encode("utf-8")).hexdigest()
        except (WorkspaceError, UnicodeDecodeError):
            current = ""
        if current != base_hashes[sub_rel]:
            out.append({"path": rel, "bytes": size, "target": sub_rel, "change": "modified"})
    return out


def _next_agent_ids(session: Session, names: List[str]) -> Dict[str, str]:
    """Allocate session-unique sub_* agent IDs so repeated Max turns map cleanly in the UI."""
    used = {
        agent
        for e in session.events()
        for agent in (e.get("agent"), e.get("agent_id"))
        if isinstance(agent, str) and agent.startswith("sub_")
    }
    assigned: Dict[str, str] = {}
    for name in names:
        base = agent = f"sub_{name}"
        suffix = 2
        while agent in used:
            agent = f"{base}_{suffix}"
            suffix += 1
        used.add(agent)
        assigned[name] = agent
    return assigned


def _next_wave_round(session: Session) -> int:
    rounds = [int(e.get("round") or 0) for e in session.events() if e.get("type") == "dispatch_accepted"]
    return max(rounds, default=0) + 1


def _next_scratch_round(session: Session) -> str:
    found = [0]
    for rel, _ in session.workspace.files():
        m = re.match(r"^_max/r(\d+)/", rel)
        if m:
            found.append(int(m.group(1)))
    return f"_max/r{max(found) + 1}"


def _prior_context_note(prior_history: List[Dict[str, Any]]) -> str:
    """Compact summary of earlier conversation turns so parallel attempts inherit turn-1 rules/facts."""
    if len(prior_history) <= 1:
        return ""
    body = prior_history[1:]
    parts: List[str] = []
    # Preserve opening user rules + most recent turns within ~8K chars total.
    for idx, msg in enumerate(body):
        role = msg.get("role")
        content = msg.get("content")
        if role == "tool" or not isinstance(content, str) or not content.strip():
            continue
        if role == "assistant" and msg.get("tool_calls"):
            continue
        tag = "User" if role == "user" else "Assistant"
        text = content.strip()
        if len(text) > 2000:
            text = text[:1000] + "\n...\n" + text[-1000:]
        parts.append(f"[{tag} #{idx + 1}]: {text}")
    if not parts:
        return ""
    joined = "\n\n".join(parts)
    if len(joined) > 8000:
        joined = joined[:2000] + "\n\n...[earlier turns omitted]...\n\n" + joined[-5800:]
    return "=== EARLIER CONVERSATION CONTEXT ===\n" + joined + "\n=== END CONTEXT ===\n\n"


def _attempt_count(est_prompt: int) -> int:
    return MAX_ATTEMPTS_LONG_PROMPT if est_prompt > LONG_PROMPT_THRESHOLD else MAX_ATTEMPTS_DEFAULT


def _build_specs(session: Session, count: int, scratch_root: Optional[str] = None) -> List[AttemptSpec]:
    chosen = ANGLES[:max(1, min(count, len(ANGLES)))]
    ids = _next_agent_ids(session, [name for name, _, _ in chosen])
    specs = []
    for idx, (name, label, guidance) in enumerate(chosen):
        owns = [f"{scratch_root}/{name}/"] if scratch_root else []
        specs.append(AttemptSpec(name=name, agent=ids[name], label=label, guidance=guidance,
                                 seed=BASE_SEEDS[idx % len(BASE_SEEDS)], owns=owns))
    return specs


# -------------------------------------------------------------------------------- Chat + Max
def run_quick_max(core, session: Session, text: str, control: RunControl) -> Dict[str, Any]:
    """Chat mode with effort='max': 2-3 bounded parallel attempts -> 1 grounded synthesizer."""
    from .core import QUICK_SYSTEM

    messages = session.rebuild_messages("quick")
    system, text = web_turn_prompt(QUICK_SYSTEM, messages, text, control.web_search)
    compact_at = core.solo_config.compact_at_tokens or (
        int(core.scheduler.budget * 0.75) if core.scheduler is not None else None
    )
    sink = session.sink("quick")
    if not messages:
        messages = [{"role": "system", "content": system}]
        sink.emit("message", role="quick", index=0, message=messages[0])
    prior_messages = list(messages)
    user = {"role": "user", "content": text}
    messages.append(user)
    sink.emit("message", role="quick", index=len(messages) - 1, message=user)
    est_prompt, _, _ = resolve_prompt_tokens(
        messages, client=core.llm, threshold=compact_at, budget=LONG_PROMPT_THRESHOLD,
        reasoning_effort=ATTEMPT_EFFORT, cancel_event=control.cancel, conservative=True,
    )
    if compact_at and est_prompt > compact_at:
        replaced = compact_messages(messages, keep=6, todo=[], target_tokens=compact_at)
        if replaced is not None:
            sink.emit("messages_replaced", role="quick", reason="compaction", before=len(messages),
                      after=len(replaced), prompt_tokens=est_prompt, messages=replaced)
            messages = replaced
            prior_messages = messages[:-1]
            est_prompt = estimate_prompt_tokens(messages)

    n = _attempt_count(est_prompt)
    specs = _build_specs(session, n, scratch_root=None)
    host = session.sink("host")
    host.emit("dispatch_accepted", round=_next_wave_round(session),
              subtitle=f"{n} independent attempts · verified & synthesized",
              members=[{"name": s.name, "effort": ATTEMPT_EFFORT, "owns": []} for s in specs])
    host.emit("wave_started", kind="spawn", members=[s.name for s in specs],
              agent_ids={s.name: s.agent for s in specs})

    answer_budget = min(2048, max(1, core.quick_max_tokens // 4))
    synth_reasoning_cap = max(1, core.quick_max_tokens - answer_budget)
    attempt_reasoning_cap = min(ATTEMPT_REASONING_CAP, synth_reasoning_cap)
    sub_compact = min(compact_at or ATTEMPT_COMPACT_TOKENS, ATTEMPT_COMPACT_TOKENS)
    outcomes: Dict[str, AttemptOutcome] = {}
    tail = _TailGraceGuard(len(specs), grace_s=TAIL_GRACE_S)

    def run_branch(spec: AttemptSpec) -> None:
        host.emit("member_started", member=spec.name, agent_id=spec.agent, effort=ATTEMPT_EFFORT, owns=[], rework=0)
        branch_sink = session.sink(spec.agent)
        branch_control = _BranchControl(control, tail.trim_event)
        angle_prompt = (f"{text}\n\n[Independent solver angle — {spec.label}: {spec.guidance} "
                        "Give a concise, complete final answer.]")
        try:
            if branch_control.paused:
                branch_control.checkpoint()
            if branch_control.cancel.is_set():
                st = "cancelled" if control.cancel.is_set() else "tail_trimmed"
                out = AttemptOutcome(spec=spec, status=st)
            elif control.web_search:
                cfg = AgentConfig(
                    tools=[],
                    system=system,
                    effort=ATTEMPT_EFFORT,
                    max_turns=ATTEMPT_MAX_TURNS,
                    turn_max_tokens=core.quick_max_tokens,
                    turn_reasoning_cap=attempt_reasoning_cap,
                    turn_answer_reserve=answer_budget,
                    compact_at_tokens=sub_compact,
                    deadline_s=ATTEMPT_DEADLINE_S,
                    extra_tools=core.web_tools(),
                    seed=spec.seed,
                    temperature=0.65,
                )
                res = run_agent(core.llm_for(session, spec.agent, "sub"), angle_prompt, cfg,
                                workspace=session.workspace, log=branch_sink, role=spec.agent,
                                history=list(prior_messages), control=branch_control)
                st = "tail_trimmed" if (res.status == "cancelled" and not control.cancel.is_set() and tail.trim_event.is_set()) else res.status
                out = AttemptOutcome(spec=spec, status=st, answer=res.answer.strip(),
                                     turns=res.turns, tokens=res.charged_tokens, error=res.error)
            else:
                branch_msgs = [*messages[:-1], {"role": "user", "content": angle_prompt}]
                tr = core.llm_for(session, spec.agent, "sub").generate_trajectory(
                    branch_msgs, branch_id=spec.agent, reasoning_effort=ATTEMPT_EFFORT,
                    max_tokens=core.quick_max_tokens, reasoning_cap=attempt_reasoning_cap,
                    answer_budget_on_force=answer_budget, enable_loop_guard=True,
                    seed=spec.seed, temperature=0.65, logprobs=False, cancel_event=branch_control.cancel,
                )
                branch_sink.emit("model_turn", role=spec.agent, turn=1, **model_turn_usage(tr, branch_msgs),
                                 finish=tr.finish_reason, forced_close=tr.forced_think_close,
                                 reasoning=tr.reasoning[-6000:], content=tr.content[:8000])
                if tr.aborted:
                    if tr.abort_reason == "sibling_early_exit":
                        st = "cancelled" if control.cancel.is_set() else "tail_trimmed"
                    else:
                        st = "error"
                    out = AttemptOutcome(spec=spec, status=st, error=tr.infra_error)
                else:
                    out = AttemptOutcome(spec=spec, status="done", answer=tr.content.strip(),
                                         turns=1, tokens=tr.total_gen_tokens)
        except Exception as exc:
            out = AttemptOutcome(spec=spec, status="error", error=f"{type(exc).__name__}: {exc}")
        outcomes[spec.name] = out
        tail.note_finished(out.status == "done" and bool(out.answer))
        summary = (out.answer or out.error or out.status)[:400]
        report = {
            "name": spec.name,
            "status": "done" if out.status == "done" and out.answer else out.status,
            "summary": summary,
            "agent_status": out.status,
            "turns": out.turns,
            "tokens": out.tokens,
            "host_checks": [],
            "checks_cancelled": control.cancel.is_set(),
            "files": [],
            "reworks": 0,
            "no_progress": False,
        }
        host.emit("member_report", member=spec.name, agent_id=spec.agent, report=report)

    threads = [threading.Thread(target=run_branch, args=(s,), daemon=True, name=f"{session.id}-{s.agent}")
               for s in specs]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        tail.close()

    ordered = [outcomes[s.name] for s in specs]
    succeeded = [o for o in ordered if o.status == "done" and o.answer]
    cancelled = control.cancel.is_set()
    host.emit("wave_finished", members=[s.name for s in specs],
              all_passed=(not cancelled and bool(succeeded)), team_checks=[], cancelled=cancelled,
              summary=(f"{len(succeeded)}/{len(specs)} attempts finished · synthesizing final answer"
                       if not cancelled else "Stopped before synthesis"))
    if cancelled:
        return {"status": "cancelled"}
    if not succeeded:
        err = next((o.error for o in ordered if o.error), "all Max attempts failed")
        return {"status": "error", "error": err}

    # Synthesizer: judge candidate answers critically and emit one clean reply to the Chat history.
    blocks = []
    for o in ordered:
        body = o.answer[:ATTEMPT_ANSWER_CHARS] if o.answer else f"[{o.status}: {o.error or 'no answer'}]"
        blocks.append(f"=== {o.spec.name} ({o.spec.label}) ===\n{body}")
    synth_user = (
        f"USER QUESTION:\n{text}\n\n"
        f"INDEPENDENT PARALLEL ATTEMPTS ({len(succeeded)}/{len(specs)} succeeded):\n\n"
        + "\n\n".join(blocks)
        + "\n\nSYNTHESIS INSTRUCTIONS:\n"
        "Compare the independent attempts critically. Trust agreement backed by sound derivation; where they "
        "disagree, check each step carefully to pinpoint the exact error instead of blindly averaging. "
        "Provide one clear, complete, authoritative final answer directly to the user."
    )
    synth_msgs = [*messages[:-1], {"role": "user", "content": synth_user}]
    tr = core.llm_for(session, "quick", "quick").generate_trajectory(
        synth_msgs, branch_id="quick_max_synth", reasoning_effort="xhigh",
        max_tokens=core.quick_max_tokens, reasoning_cap=synth_reasoning_cap,
        answer_budget_on_force=answer_budget, enable_loop_guard=True,
        temperature=0.4, logprobs=False, cancel_event=control.cancel,
    )
    sink.emit("model_turn", role="quick", turn=1, **model_turn_usage(tr, synth_msgs),
              finish=tr.finish_reason, forced_close=tr.forced_think_close,
              reasoning=tr.reasoning[-6000:], content=tr.content[:8000])
    if tr.aborted:
        return {"status": "cancelled" if tr.abort_reason == "sibling_early_exit" else "error",
                "error": tr.infra_error}
    reply = {"role": "assistant", "content": tr.content, "reasoning_content": tr.reasoning}
    sink.emit("message", role="quick", index=len(messages), message=reply)
    session.append("answer", agent="quick", text=tr.content.strip(), status="done",
                   team=[s.name for s in specs])
    return {"status": "done", "members": len(specs)}


# -------------------------------------------------------------------------------- Work / Ultra + Max
def run_parallel_attempts(
    core,
    session: Session,
    text: str,
    control: RunControl,
    *,
    prior_history: List[Dict[str, Any]],
    web: bool,
    extra_tools: Optional[Dict[str, ExtraTool]] = None,
) -> Tuple[Optional[str], List[str], Optional[str]]:
    """Run 2-3 isolated sandboxed attempts in parallel and build a verified dossier for the Lead.

    Returns ``(judge_context_or_None, attempt_names, fatal_error_or_None)``. The caller supplies the user message.
    """
    est, _, _ = resolve_prompt_tokens(
        [*prior_history, {"role": "user", "content": text}],
        client=core.llm, budget=LONG_PROMPT_THRESHOLD,
        reasoning_effort=ATTEMPT_EFFORT, cancel_event=control.cancel, conservative=True,
    )
    n = _attempt_count(est)
    scratch_root = _next_scratch_round(session)
    specs = _build_specs(session, n, scratch_root=scratch_root)
    seeded_files, base_hashes = _seed_project_replicas(session.workspace, specs)
    host = session.sink("host")
    subtitle = (f"{n} independent isolated replicas · cross-verified"
                if seeded_files else f"{n} independent sandboxed attempts · cross-verified")
    host.emit("dispatch_accepted", round=_next_wave_round(session),
              subtitle=subtitle,
              members=[{"name": s.name, "effort": ATTEMPT_EFFORT, "owns": s.owns} for s in specs])
    host.emit("wave_started", kind="spawn", members=[s.name for s in specs],
              agent_ids={s.name: s.agent for s in specs})

    sub_compact = min(getattr(core.ultra_settings, "sub_compact_at_tokens", None) or ATTEMPT_COMPACT_TOKENS,
                      ATTEMPT_COMPACT_TOKENS)
    prior_note = _prior_context_note(prior_history)
    base_extra = dict(extra_tools or {})
    if web:
        base_extra.update(core.web_tools())
    outcomes: Dict[str, AttemptOutcome] = {}
    tail = _TailGraceGuard(len(specs), grace_s=TAIL_GRACE_S)

    def run_one(spec: AttemptSpec) -> None:
        own_dir = spec.owns[0]
        host.emit("member_started", member=spec.name, agent_id=spec.agent, effort=ATTEMPT_EFFORT,
                  owns=spec.owns, rework=0)
        branch_control = _BranchControl(control, tail.trim_event)
        cfg = AgentConfig(
            tools=list(SOLO_TOOLS),
            system=ATTEMPT_SYSTEM,
            effort=ATTEMPT_EFFORT,
            max_turns=ATTEMPT_MAX_TURNS,
            turn_max_tokens=ATTEMPT_TURN_MAX_TOKENS,
            turn_reasoning_cap=ATTEMPT_REASONING_CAP,
            turn_answer_reserve=ATTEMPT_ANSWER_RESERVE,
            compact_at_tokens=sub_compact,
            token_budget=ATTEMPT_TOKEN_BUDGET,
            deadline_s=ATTEMPT_DEADLINE_S,
            write_scope=list(spec.owns),
            sandbox_root_prefix=own_dir if seeded_files else None,
            extra_tools=dict(base_extra),
            seed=spec.seed,
            temperature=0.65,
        )
        if seeded_files:
            preview = ", ".join(seeded_files[:25]) + (f" (+{len(seeded_files) - 25} more)" if len(seeded_files) > 25 else "")
            replica_note = (
                f"YOUR ISOLATED PROJECT REPLICA (pre-seeded copy of {len(seeded_files)} project files; "
                f"the only path you may write): `{own_dir}`\n"
                f"Seeded files: {preview}\n"
                f"Edit files strictly inside `{own_dir}` (e.g. `{own_dir}{seeded_files[0]}`). "
                "When you run `run_tests` or `run_python`, the sandbox automatically uses your replica folder as "
                "project root so imports resolve to YOUR modified files (never stale root files). "
                "Verify once with real tools, then reply IMMEDIATELY with what you changed, check result, and file paths."
            )
        else:
            replica_note = (
                f"YOUR SCRATCH FOLDER (the only path you may write): `{own_dir}`\n"
                "Write ONE concise script/implementation under your scratch folder (never overwrite root files), "
                "verify it once with real tools (`run_python` / `run_tests` / `check_web` / `check_visual`), and "
                "reply IMMEDIATELY with your exact verified answer, check result, and file path (do not write extra "
                "redundant re-implementations; the Lead Judge will cross-compare all parallel attempts)."
            )
        prompt = (
            f"{prior_note}"
            f"=== TASK ===\n{text}\n=== END TASK ===\n\n"
            f"YOUR INDEPENDENT ANGLE ({spec.label}): {spec.guidance}\n"
            f"{replica_note}"
        )
        verified = False
        try:
            res = run_agent(core.llm_for(session, spec.agent, "sub"), prompt, cfg,
                            workspace=session.workspace, log=session.sink(spec.agent),
                            role=spec.agent, control=branch_control)
            files = _attempt_changed_files(session.workspace, own_dir, base_hashes)
            st = ("tail_trimmed"
                  if (res.status == "cancelled" and not control.cancel.is_set() and tail.trim_event.is_set())
                  else res.status)
            out = AttemptOutcome(spec=spec, status=st, answer=res.answer.strip(),
                                 ledger=res.ledger(), turns=res.turns, tokens=res.charged_tokens,
                                 files=files, error=res.error)
            verified = (st == "done" and bool(out.answer) and _has_clean_verification(res.evidence))
        except Exception as exc:
            out = AttemptOutcome(spec=spec, status="error", error=f"{type(exc).__name__}: {exc}")
        outcomes[spec.name] = out
        tail.note_finished(verified)
        summary = (out.answer or out.error or out.status)[:400]
        report = {
            "name": spec.name,
            "status": "done" if out.status == "done" else out.status,
            "summary": summary,
            "agent_status": out.status,
            "turns": out.turns,
            "tokens": out.tokens,
            "host_checks": [],
            "checks_cancelled": control.cancel.is_set(),
            "files": out.files,
            "reworks": 0,
            "no_progress": False,
        }
        host.emit("member_report", member=spec.name, agent_id=spec.agent, report=report)

    threads = [threading.Thread(target=run_one, args=(s,), daemon=True, name=f"{session.id}-{s.agent}")
               for s in specs]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        tail.close()

    ordered = [outcomes[s.name] for s in specs]
    succeeded = [o for o in ordered if o.status == "done" and o.answer]
    cancelled = control.cancel.is_set()
    names = [s.name for s in specs]
    host.emit("wave_finished", members=names, all_passed=(not cancelled and bool(succeeded)),
              team_checks=[], cancelled=cancelled,
              summary=(f"{len(succeeded)}/{len(specs)} sandboxed attempts finished · Lead judging & integrating"
                       if not cancelled else "Stopped before synthesis"))
    if cancelled:
        return None, names, None
    if all(o.status == "error" for o in ordered):
        err = next((o.error for o in ordered if o.error), "all Max attempts failed")
        return None, names, err

    sections = []
    for o in ordered:
        if seeded_files:
            files_str = ", ".join(
                f"{f['change']} {f['target']} <- {f['path']} ({f['bytes']} B)" for f in o.files
            ) or "none"
            files_label = "Changed replica files"
        else:
            files_str = ", ".join(f"{f['path']} ({f['bytes']} B)" for f in o.files) or "none"
            files_label = "Scratch files"
        body = o.answer[:ATTEMPT_ANSWER_CHARS] if o.answer else f"[{o.status}: {o.error or 'no final answer'}]"
        ledger = o.ledger[:2500] if o.ledger else "Verification record: no tools were run."
        sections.append(
            f"--- {o.spec.name} ({o.spec.label}) | status={o.status} | turns={o.turns} ---\n"
            f"{files_label}: {files_str}\n"
            f"{ledger}\n"
            f"Candidate answer:\n{body}"
        )

    merge_hint = (
        "2. Each attempt worked in an isolated copy of the existing project. Inspect the changed replica file(s) "
        f"under `{scratch_root}/`, pick/combine the strongest fix, promote each winning file into the root project "
        "(use `assemble_files(path='<target>', parts=['<replica_file>'])` to copy verbatim, or `edit_file` to merge "
        "specific hunks), and ALWAYS re-run the real verification tests at the workspace root yourself.\n"
        if seeded_files else
        "2. If the task asks for deliverable files in the task folder, read the strongest candidate(s) from "
        f"`{scratch_root}/`, cross-test against edge cases from all attempts (fixing any flaws), write the clean "
        "final deliverable files in the requested paths (NOT under `_max/`, or copy verbatim with `assemble_files`), "
        "and run the real verification tools yourself.\n"
    )
    judge_context = (
        f"[MAX MODE — PARALLEL VERIFICATION DOSSIER ({len(succeeded)}/{len(specs)} completed)]\n"
        f"The host ran {len(specs)} independent sandboxed attempts in parallel under `{scratch_root}/`.\n"
        "Each attempt's Verification record below was written by the host from real tool outputs; "
        "claims without passing checks are unverified.\n\n"
        + "\n\n".join(sections)
        + "\n\nYOUR JOB AS LEAD JUDGE & INTEGRATOR:\n"
        "1. Compare all attempts' answers, scratch files, and host verification records carefully.\n"
        + merge_hint
        + "3. If the task asks for an exact analytical/numerical answer and all verified attempts agree, run a brief "
        "sanity check (or run a decisive Python check to break any disagreement) and give one authoritative final answer.\n"
        "4. Never blindly trust an unverified claim or copy a bug from a majority vote; rely on real tool evidence."
    )
    return judge_context, names, None
