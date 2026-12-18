"""The harness core: the one entry point every client uses (product decision 2026-12-08: strict split).

The web workbench, the command line and the OpenAI-compatible gateway all call these methods and read the
session event stream; none of them touches agents, tools or files directly. One HarnessCore per process owns
the sessions it writes (a session has exactly one writing process).

Modes, chosen per session:
  quick  one model call with the conversation so far, no tools, effort "high" - the fast everyday answer
  solo   the single-agent tool loop (Phase 1): write, run, read real results, fix
  ultra  the coordinator with up to 4 sub-agents (Phase 2-6; registered by the orchestrator module)

A message may carry the reasoning effort the user picked (off / low / high / xhigh); it replaces the mode's
default for that message only and is recorded on the user_message event. Ultra's sub-agents keep the effort
the coordinator assigns them.

Each message runs in a background thread so clients stay responsive; stop/pause/resume act on that run.
Model calls go through ``self.llm``, which Phase 2-4 wraps with the shared slot scheduler.
"""
from __future__ import annotations

import dataclasses
import hashlib
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from .agent_loop import AgentConfig, ExtraTool, RunControl, compact_messages, fast_work_message, model_turn_usage, run_agent
from .attachments import materialize_messages_for_model, user_content_with_attachments, validate_and_save_images
from .btw import SideQuestions
from . import web_acceptance as acceptance
from .live import LiveBoard, LiveClient
from .max_mode import run_parallel_attempts, run_quick_max
from .scheduler import ScheduledClient, SlotScheduler, estimate_prompt_tokens, resolve_prompt_tokens
from .sessions import MODES, Session, SessionError, SessionStore
from .visual import actionable, browser_capturer, check_visual_tool, entry_sheet
from .web_search import web_tools as default_web_tools, web_turn_prompt

QUICK_SYSTEM = ("You are a helpful, precise assistant running fully offline on the user's Mac. Answer directly "
                "and concisely; say so when you are unsure.")

# What a user may pick per message: off / low / high / xhigh go straight to the model template;
# "max" runs bounded parallel attempts + verified synthesis via max_mode.py (never sent raw to llama-server).
USER_EFFORTS = ("off", "low", "high", "xhigh", "max")

Runner = Callable[["HarnessCore", Session, str, RunControl], Dict[str, Any]]


class _Run:
    def __init__(self, session_id: str, control: RunControl) -> None:
        self.session_id = session_id
        self.control = control
        self.thread: Optional[threading.Thread] = None
        self.done = threading.Event()
        self.outcome: Dict[str, Any] = {}


class HarnessCore:
    def __init__(self, llm, store: Optional[SessionStore] = None, *,
                 solo_config: Optional[AgentConfig] = None, quick_effort: str = "high",
                 quick_max_tokens: int = 8192, scheduler: Optional[SlotScheduler] = None,
                 ultra_settings=None,
                 web_tool_factory: Optional[Callable[[], Dict[str, ExtraTool]]] = None) -> None:
        self.llm = llm
        self.scheduler = scheduler
        if scheduler is not None:
            scheduler.on_event = self._on_scheduler_event
        self.store = store or SessionStore()
        self.solo_config = solo_config or AgentConfig()
        # Only the workbench owns profile changes. CLI and overnight runs never switch or capture here.
        self.web_review: Optional[Callable[..., Dict[str, Any]]] = None
        self.quick_effort = quick_effort
        self.quick_max_tokens = quick_max_tokens
        self._web_tool_factory = web_tool_factory or default_web_tools
        self._open: Dict[str, Session] = {}
        self._runs: Dict[str, _Run] = {}
        self._lock = threading.RLock()
        self.live = LiveBoard()  # what each agent is doing right now (workbench live view; memory only)
        self.btw = SideQuestions(llm, scheduler, self._side_snapshot)
        from .orchestrator import UltraSettings, run_ultra
        self.ultra_settings = ultra_settings or UltraSettings()
        self.runners: Dict[str, Runner] = {"quick": _run_quick, "solo": _run_solo, "ultra": run_ultra}
        self._recover_interrupted()

    # ------------------------------------------------------------------ model access
    def reconfigure_limits(self, *, n_slots: int, ctx_size: int, compact_at_tokens: int) -> None:
        """Sync scheduler slots/context and compaction threshold after a runtime profile switch."""
        if self.scheduler is not None:
            self.scheduler.reconfigure(n_slots, ctx_size)
        self.solo_config.compact_at_tokens = int(compact_at_tokens)

    def web_tools(self) -> Dict[str, ExtraTool]:
        return self._web_tool_factory()

    def llm_for(self, session: Session, agent: str, kind: str = "agent"):
        """The client an agent must use: through the shared scheduler when there is one, reporting to the live
        board either way."""
        client = self.llm if self.scheduler is None else ScheduledClient(self.scheduler, self.llm,
                                                                         f"{session.id}:{agent}", kind=kind)
        return LiveClient(client, self.live, session.id, agent)

    def _on_scheduler_event(self, kind: str, data: Dict[str, Any]) -> None:
        key = data.get("key") or data.get("owner") or ""
        session_id, _, agent = key.partition(":")
        with self._lock:
            session = self._open.get(session_id)
        if session is not None and session.writable:
            try:
                session.append("scheduler", agent="host", event=kind, for_agent=agent,
                               **{k: v for k, v in data.items() if k not in ("key", "owner", "agent", "type")})
            except Exception:
                pass

    # ------------------------------------------------------------------ sessions
    def _session(self, session_id: str) -> Session:
        with self._lock:
            session = self._open.get(session_id)
            if session is None:
                session = self.store.open(session_id, writable=True)
                self._open[session_id] = session
            return session

    def _recover_interrupted(self) -> None:
        """A session left 'running' or 'paused' by a process that died is marked stopped (it can continue)."""
        for meta in self.store.list():
            if meta.get("status") in ("running", "paused"):
                try:
                    session = self._session(meta["id"])
                except SessionError:
                    continue  # another live process owns it
                session.append("interrupted", agent="host", previous_status=meta["status"])
                session.update_meta(status="stopped")

    def create_session(self, title: str = "", mode: str = "ultra") -> Dict[str, Any]:
        session = self.store.create(title, mode)
        with self._lock:
            self._open[session.id] = session
        return session.meta

    def list_sessions(self) -> List[Dict[str, Any]]:
        rows = self.store.list()
        with self._lock:
            for row in rows:
                row["live"] = row["id"] in self._runs
        return rows

    def get_session(self, session_id: str) -> Dict[str, Any]:
        session = self._session(session_id)
        meta = session.meta
        events = session.events()
        todo = next((e["items"] for e in reversed(events) if e["type"] == "todo"), [])
        usage = [e for e in events if e["type"] == "model_turn"]
        last = usage[-1] if usage else {}
        return {**meta, "last_seq": session.seq, "todo": todo, "live": session_id in self._runs,
                "context": {"prompt_tokens": last.get("prompt_tokens"), "cached_tokens": last.get("cached_tokens")},
                "evidence": [{k: e.get(k) for k in ("agent", "tool", "ok", "data")}
                             for e in events if e["type"] == "tool_finished"]}

    def rename(self, session_id: str, title: str) -> Dict[str, Any]:
        return self._session(session_id).update_meta(title=title)

    def set_mode(self, session_id: str, mode: str) -> Dict[str, Any]:
        """Change how the next message is handled. Only before the first message: each mode keeps its own
        conversation, so switching later would silently drop what was said."""
        session = self._session(session_id)
        if mode not in MODES:
            raise SessionError(f"unknown mode {mode!r}")
        if session_id in self._runs or any(e["type"] == "user_message" for e in session.events()):
            raise SessionError("the mode is fixed once the conversation has started; start a new session")
        return session.update_meta(mode=mode)

    def is_live(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._runs

    def live_view(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            view = self.live.snapshot(session_id)
            view["live"] = session_id in self._runs
        return view

    def _side_snapshot(self, session_id: str):
        with self._lock:
            session = self.store.open(session_id)
            live = self.live.snapshot(session_id)
        return session.events(), live

    def delete_session(self, session_id: str) -> str:
        with self._lock:
            if session_id in self._runs:
                raise SessionError("stop the session before deleting it")
            session = self._open.pop(session_id, None)
            if session is not None:
                session.close()
            entry = self.store.delete(session_id)
            self.btw.discard_session(session_id)
            return entry

    def restore_session(self, trash_entry: str) -> str:
        with self._lock:
            return self.store.restore(trash_entry)

    def events(self, session_id: str, since: int = 0) -> List[Dict[str, Any]]:
        return self.store.open(session_id).events(since)

    def subscribe(self, session_id: str, callback: Callable[[Dict[str, Any]], None]) -> Callable[[], None]:
        return self._session(session_id).subscribe(callback)

    # ------------------------------------------------------------------ running
    def send_message(self, session_id: str, text: str, *, require_team: bool = False,
                     effort: Optional[str] = None, web_search: bool = False, fast: bool = False,
                     images: Optional[List[Any]] = None) -> Dict[str, Any]:
        if not isinstance(text, str):
            raise SessionError("message must be text")
        has_images = isinstance(images, list) and len(images) > 0
        if not text.strip():
            if has_images:
                text = "Describe and analyze the attached image(s)."
            else:
                raise SessionError("message must be non-empty text")
        if not isinstance(fast, bool):
            raise SessionError("fast must be a boolean")
        if effort is not None and effort not in USER_EFFORTS:
            raise SessionError(f"effort must be one of {', '.join(USER_EFFORTS)}")
        with self._lock:
            if session_id in self._runs:
                raise SessionError("this session is still working; stop it or wait")
            session = self._session(session_id)
            mode = session.meta["mode"]
            runner = self.runners.get(mode)
            if runner is None:
                raise SessionError(f"mode {mode!r} is not available yet")
            attachments = validate_and_save_images(session.workspace, images) if images is not None else []
            run = _Run(session_id, RunControl())
            run.control.require_team = bool(require_team)
            run.control.effort = effort
            run.control.web_search = bool(web_search)
            run.control.fast = fast
            run.control.attachments = attachments
            self._runs[session_id] = run
        if session.meta["title"] == "New session":
            session.update_meta(title=text.strip().splitlines()[0][:60])
        extra: Dict[str, Any] = {"fast": fast}
        if require_team:
            extra["require_team"] = True
        if effort is not None:
            extra["effort"] = effort
        if web_search:
            extra["web_search"] = True
        if attachments:
            extra["attachments"] = attachments
        session.append("user_message", agent="host", text=text, **extra)
        session.update_meta(status="running")

        def work() -> None:
            outcome: Dict[str, Any]
            try:
                outcome = runner(self, session, text, run.control)
            except Exception as exc:  # the session must never be left 'running'
                outcome = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            # Limits and stalls keep the files so "继续" can pick up the work again.
            status = {"done": "done", "cancelled": "stopped", "max_turns": "incomplete", "budget": "incomplete",
                      "deadline": "incomplete", "stalled": "incomplete"}.get(outcome.get("status"), "failed")
            if run.control.cancel.is_set():
                status = "stopped"
            run.outcome = dict(outcome, session_status=status)
            try:
                session.append("run_finished", agent="host", status=status, detail=outcome.get("status"),
                               error=outcome.get("error"))
                session.update_meta(status=status)
            finally:
                if self.scheduler is not None:
                    self.scheduler.release_session(session_id)
                with self._lock:
                    self.live.clear(session_id)
                    self._runs.pop(session_id, None)
                run.done.set()

        run.thread = threading.Thread(target=work, name=f"session-{session_id}", daemon=True)
        run.thread.start()
        return {"accepted": True, "session": session_id, "mode": mode}

    def edit_message(self, session_id: str, seq: int, text: str, *, require_team: bool = False,
                     effort: Optional[str] = None, web_search: bool = False, fast: bool = False,
                     images: Optional[List[Any]] = None) -> Dict[str, Any]:
        """Rewind the session to right before user_message ``seq`` and re-run with ``text``."""
        if not isinstance(text, str):
            raise SessionError("message must be text")
        if not isinstance(fast, bool):
            raise SessionError("fast must be a boolean")
        if effort is not None and effort not in USER_EFFORTS:
            raise SessionError(f"effort must be one of {', '.join(USER_EFFORTS)}")
        with self._lock:
            if session_id in self._runs:
                raise SessionError("this session is still working; stop it or wait")
            session = self._session(session_id)
            target = next((e for e in session.events() if e.get("seq") == seq and e.get("type") == "user_message"), None)
            effective_images = (target.get("attachments") if target else None) if images is None else images
            if not text.strip():
                if isinstance(effective_images, list) and len(effective_images) > 0:
                    text = "Describe and analyze the attached image(s)."
                else:
                    raise SessionError("message must be non-empty text")
            old_title = session.meta.get("title", "")
            removed = session.rewind_before(seq)
            effective_images = removed.get("attachments") if images is None else images
            old_auto = str(removed.get("text") or "").strip().splitlines()[0][:60] if removed.get("text") else ""
            has_earlier_user = any(e.get("type") == "user_message" for e in session.events())
            if not has_earlier_user and old_title == old_auto:
                session.update_meta(title=text.strip().splitlines()[0][:60])
            files_retained = session.meta["mode"] in ("solo", "ultra") and bool(session.workspace.files())
            session.append("history_edited", agent="host", edited_seq=seq, files_retained=files_retained)
            return self.send_message(session_id, text, require_team=require_team, effort=effort, web_search=web_search,
                                     fast=fast, images=effective_images)

    def _live(self, session_id: str) -> _Run:
        with self._lock:
            run = self._runs.get(session_id)
        if run is None:
            raise SessionError("this session is not working right now")
        return run

    def stop(self, session_id: str) -> None:
        run = self._live(session_id)
        run.control.stop()
        self._session(session_id).append("stop_requested", agent="host")

    def pause(self, session_id: str) -> None:
        run = self._live(session_id)
        run.control.pause()
        session = self._session(session_id)
        session.append("pause_requested", agent="host")
        session.update_meta(status="paused")

    def resume(self, session_id: str) -> None:
        run = self._live(session_id)
        session = self._session(session_id)
        session.update_meta(status="running")
        run.control.resume()

    def wait(self, session_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        with self._lock:
            run = self._runs.get(session_id)
        if run is not None and not run.done.wait(timeout):
            raise TimeoutError(f"session {session_id} still working")
        return self.get_session(session_id)

    def shutdown(self, timeout: float = 30.0) -> None:
        side_runs = self.btw.stop_all(shutdown=True)
        with self._lock:
            runs = list(self._runs.values())
        for run in runs:
            run.control.stop()
        end = time.monotonic() + timeout
        for done in [run.done for run in runs] + side_runs:
            done.wait(max(0.0, end - time.monotonic()))
        with self._lock:
            sessions, self._open = list(self._open.values()), {}
        for session in sessions:
            session.close()


# ---------------------------------------------------------------------- mode runners
def _run_solo(core: HarnessCore, session: Session, text: str, control: RunControl) -> Dict[str, Any]:
    cfg = core.solo_config
    request = text
    history = session.rebuild_messages("solo")
    web = control.web_search
    system, text = web_turn_prompt(cfg.system, history, text, web)
    vision = (core.llm_for(session, "visual_review", "sub")
              if getattr(getattr(core.llm, "client", core.llm), "vision_enabled", False) else None)
    capturer = browser_capturer()
    visual = check_visual_tool(capturer, vision)
    visual_extra = {"check_visual": ExtraTool(visual["spec"], visual["handler"])}

    items = []
    review = {}
    start_seq = session.seq
    if core.web_review and control.effort != "max" and acceptance.WEB_REQUEST.search(request):
        items = acceptance.requirements(request)
        session.append("web_requirements", agent="host", items=items)

    def final_review(deadline, path="index.html"):
        if core.web_review is None:
            return {"ok": False, "reason": "no_workbench"}
        try:
            sheet = entry_sheet(session.workspace, capturer, path)
        except Exception:
            sheet = None
        if not sheet:
            return {"ok": False, "reason": "capture_failed"}
        verdict = core.web_review(session, request, sheet, control.cancel, deadline)
        if items and isinstance(verdict, dict) and not control.cancel.is_set() and time.monotonic() < deadline:
            review.update(path=path, verdict=verdict, seq=session.seq, sha256=hashlib.sha256(sheet).hexdigest())
        if isinstance(verdict, dict) and verdict.get("ok"):
            verdict = {**verdict, **{key: actionable(verdict.get(key) or []) for key in ("defects", "missing")}}
        return verdict

    cfg = dataclasses.replace(cfg, system=system, extra_tools={**visual_extra, **cfg.extra_tools},
                              limit_handover=True, web_finish_turns=8 if control.effort != "max" else 0,
                              web_final_review=final_review if control.effort != "max" else None)
    if web:
        cfg = dataclasses.replace(cfg, extra_tools={**cfg.extra_tools, **core.web_tools()})
    attempt_names: List[str] = []
    judge_context = acceptance.opening_note(items) if items else None
    effort = getattr(control, "effort", None)
    if effort == "max":
        judge_context, attempt_names, fatal_error = run_parallel_attempts(
            core, session, text, control, prior_history=history, web=web, extra_tools=visual_extra)
        if control.cancel.is_set():
            return {"status": "cancelled"}
        if fatal_error:
            return {"status": "error", "error": fatal_error}
        cfg = dataclasses.replace(cfg, effort="xhigh", first_turn_effort=None)
    elif effort:  # an explicit choice beats the turn-1 experiment knob too
        cfg = dataclasses.replace(cfg, effort=effort, first_turn_effort=None)
    result = run_agent(core.llm_for(session, "solo", "solo"), fast_work_message(text, control), cfg,
                       workspace=session.workspace, log=session.sink("solo"),
                       role="solo", history=history, control=control, turn_context=judge_context,
                       attachments=getattr(control, "attachments", None))
    extra_answer: Dict[str, Any] = {"team": attempt_names} if attempt_names else {}
    if items and result.status == "done" and not control.cancel.is_set():
        extra_answer.update(acceptance.finish(items, session, start_seq, review, final_review,
                                              control.cancel, cfg, truncated=len(request) > 3000))
    session.append("answer", agent="solo", text=result.answer, ledger=result.ledger(), status=result.status,
                   **extra_answer)
    return {"status": result.status, "error": result.error}


def _run_quick(core: HarnessCore, session: Session, text: str, control: RunControl) -> Dict[str, Any]:
    if getattr(control, "effort", None) == "max":
        return run_quick_max(core, session, text, control)
    messages = session.rebuild_messages("quick")
    system, text = web_turn_prompt(QUICK_SYSTEM, messages, text, control.web_search)
    effort = getattr(control, "effort", None) or core.quick_effort
    compact_at = core.solo_config.compact_at_tokens or (
        int(core.scheduler.budget * 0.75) if core.scheduler is not None else None)
    attachments = getattr(control, "attachments", None) or []
    if control.web_search:
        cfg = AgentConfig(
            tools=[],
            system=system,
            effort=effort,
            max_turns=10,
            turn_max_tokens=core.quick_max_tokens,
            turn_reasoning_cap=max(1, core.quick_max_tokens // 2),
            turn_answer_reserve=min(2048, max(1, core.quick_max_tokens // 4)),
            compact_at_tokens=compact_at,
            extra_tools=core.web_tools(),
        )
        result = run_agent(core.llm_for(session, "quick", "quick"), text, cfg, workspace=session.workspace,
                           log=session.sink("quick"), role="quick", history=messages, control=control,
                           attachments=attachments)
        session.append("answer", agent="quick", text=result.answer, status=result.status)
        return {"status": result.status, "error": result.error}

    sink = session.sink("quick")
    if not messages:
        messages = [{"role": "system", "content": system}]
        sink.emit("message", role="quick", index=0, message=messages[0])
    user = {"role": "user", "content": user_content_with_attachments(text, attachments)}
    messages.append(user)
    sink.emit("message", role="quick", index=len(messages) - 1, message=user)
    if compact_at:
        est_prompt, _, _ = resolve_prompt_tokens(
            messages, client=core.llm, threshold=compact_at, reasoning_effort=effort,
            cancel_event=control.cancel, conservative=True,
        )
        if est_prompt > compact_at:
            replaced = compact_messages(messages, keep=6, todo=[], target_tokens=compact_at)
            if replaced is not None:
                sink.emit("messages_replaced", role="quick", reason="compaction", before=len(messages),
                          after=len(replaced), prompt_tokens=est_prompt, messages=replaced)
                messages = replaced
    reasoning_cap = None if effort == "off" else max(
        1, core.quick_max_tokens - min(2048, core.quick_max_tokens // 4))
    answer_budget = min(2048, max(1, core.quick_max_tokens // 4))
    quick_llm = core.llm_for(session, "quick", "quick")
    model_msgs = materialize_messages_for_model(
        messages, session.workspace, vision_enabled=bool(getattr(quick_llm, "vision_enabled", False))
    )
    tr = quick_llm.generate_trajectory(model_msgs, branch_id="quick",
                                      reasoning_effort=effort, max_tokens=core.quick_max_tokens,
                                      reasoning_cap=reasoning_cap, answer_budget_on_force=answer_budget, logprobs=False,
                                      cancel_event=control.cancel, temperature=0.6)
    sink.emit("model_turn", role="quick", turn=1, **model_turn_usage(tr, messages),
              finish=tr.finish_reason, reasoning=tr.reasoning[-6000:], content=tr.content[:8000])
    if tr.aborted:
        return {"status": "cancelled" if tr.abort_reason == "sibling_early_exit" else "error", "error": tr.infra_error}
    reply = {"role": "assistant", "content": tr.content, "reasoning_content": tr.reasoning}
    sink.emit("message", role="quick", index=len(messages), message=reply)
    session.append("answer", agent="quick", text=tr.content.strip(), status="done")
    return {"status": "done"}


assert set(MODES) >= {"quick", "solo", "ultra"}
