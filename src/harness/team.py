"""Sub-agents at work: running a wave, hand-in reports, host acceptance, send-back (Phase 2-5).

What the coordinator gets back from a sub-agent is a short report, never its thinking:
  * what the sub-agent says - status, a summary capped at SUMMARY_CHARS, open issues, change requests;
  * what the HOST measured - every acceptance check of the work order re-run by the host on the real files,
    plus the files actually present. The model's own words never decide pass/fail.
After each wave the host re-runs all teams' checks together (one member may break another's work).
Send-back continues the same sub-agent conversation from the session log with the coordinator's feedback.
Limits: at most MAX_REWORK send-backs per sub-agent; a check failing the same way after a rework is "no
progress", and further send-backs for that member are refused.
"""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import tools as T
from .agent_loop import AgentConfig, ExtraTool, RunControl, run_agent
from .dispatch import SubTask, WorkOrder, shared_read_files, sub_prompt
from .sessions import Session

SUB_TOOLS = ["write_file", "read_file", "edit_file", "list_files", "search_files", "run_python", "run_tests",
             "check_web", "assemble_files"]
# Provisional (12-08, set before any real team run; not measured): per-turn output, summary size and rework
# rounds for sub-agents. Re-check when Ultra dispatch is measured (roadmap 1.6).
SUB_TURN_MAX_TOKENS = 24576
SUMMARY_CHARS = 1500
MAX_REWORK = 2

SUB_SYSTEM = """You are a member of a small engineering team on an offline Mac, working in a shared task folder.
- Do exactly your job; you may only write the files/folders you were given. If another file must change, say so
  in your report's change_requests instead.
- Write files directly via write_file(path, content) without duplicating code in your reply (split files over ~200 lines with append=true).
- Verify with the checks you were given (run_tests / check_web / run_python) and fix what fails.
- Batch independent reads or web searches in one turn, up to six calls. Put writes and checks that depend on
  them in execution order. When finished, call submit_report on its own. The host re-runs every check."""

REPORT_TOOL = {"type": "function", "function": {
    "name": "submit_report",
    "description": "Hand in your job. Call once, at the end.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["status", "summary"],
                   "properties": {
                       "status": {"type": "string", "enum": ["done", "partial", "blocked"]},
                       "summary": {"type": "string", "description": "what you built and verified, briefly"},
                       "open_issues": {"type": "array", "description": "short strings"},
                       "change_requests": {"type": "array", "description": "changes needed outside your files"}}}}}


@dataclass
class Member:
    task: SubTask
    agent: str
    reworks: int = 0
    last_failures: Optional[List[str]] = None
    no_progress: bool = False
    report: Dict[str, Any] = field(default_factory=dict)


def _strings(value: Any, limit: int = 8) -> List[str]:
    if not isinstance(value, list):
        return []
    return [str(v)[:300] for v in value[:limit] if str(v).strip()]


def _run_one_check(session: Session, check: Dict[str, str], cancel: Optional[threading.Event]) -> Optional[Dict[str, Any]]:
    if cancel is not None and cancel.is_set():
        return None
    ctx = T.ToolContext(session.workspace, cancel=cancel, max_seconds=60.0)
    args = {"path": check["path"]}
    if check["tool"] == "check_web":
        args["animated"] = False
    result = T.execute(check["tool"], ctx, args)
    if cancel is not None and cancel.is_set():
        return None
    detail = ""
    data = result.data
    if data.get("summary"):
        s = data["summary"]
        detail = f"ran {s['run']}, failures {s['failures']}, errors {s['errors']}"
    elif data.get("failed"):
        detail = "failed: " + ", ".join(map(str, data["failed"]))[:200]
    elif data.get("refused") or data.get("status"):
        detail = str(data.get("refused") or data.get("status"))[:200]
    return {"tool": check["tool"], "path": check["path"], "ok": result.ok, "detail": detail}


def host_checks(session: Session, checks: List[Dict[str, str]], cancel: Optional[threading.Event],
                *, parallel: bool = False, max_workers: int = 3) -> List[Dict[str, Any]]:
    """The host runs acceptance checks itself on the real task folder (no write scope needed: read-only use)."""
    if parallel and len(checks) > 1:
        if cancel is not None and cancel.is_set():
            return []
        with ThreadPoolExecutor(max_workers=min(max_workers, len(checks))) as pool:
            futures = [pool.submit(_run_one_check, session, check, cancel) for check in checks]
            out = [f.result() for f in futures]
        if cancel is not None and cancel.is_set():
            return []
        return [item for item in out if item is not None]
    out = []
    for check in checks:
        item = _run_one_check(session, check, cancel)
        if item is None:
            break
        out.append(item)
    return out


class Team:
    """The coordinator's view of its sub-agents within one session."""

    def __init__(self, session: Session, llm_for: Callable[[str], Any], control: RunControl, *,
                 # Provisional (12-08, not measured). One solo octopus page used ~104K tokens, so a worker owning a
                 # big module may hit 60K; watch for budget stops in roadmap 1.6 before trusting it.
                 sub_max_turns: int = 60, sub_token_budget: Optional[int] = 60000,
                 sub_deadline_s: Optional[float] = None, sub_system: str = SUB_SYSTEM,
                 sub_compact_at_tokens: Optional[int] = 35000) -> None:
        self.session, self.llm_for, self.control = session, llm_for, control
        self.sub_max_turns, self.sub_token_budget, self.sub_deadline_s = sub_max_turns, sub_token_budget, sub_deadline_s
        self.sub_system = sub_system
        self.sub_compact_at_tokens = sub_compact_at_tokens
        self.members: Dict[str, Member] = {}
        self._used_agents = {agent for e in session.events() for agent in (e.get("agent"), e.get("agent_id"))
                             if isinstance(agent, str) and agent.startswith("sub_")}
        self.extra_tools: Dict[str, ExtraTool] = {}  # e.g. check_visual, shared with members
        self.orders: List[WorkOrder] = []
        self.log = session.sink("host")

    # ------------------------------------------------------------------ one member
    def _config(self, member: Member, holder: Dict[str, Any]) -> AgentConfig:
        def submit(args: Dict[str, Any], ctx: T.ToolContext) -> T.ToolResult:
            holder["report"] = {"status": args.get("status"), "summary": str(args.get("summary", ""))[:SUMMARY_CHARS],
                                "open_issues": _strings(args.get("open_issues")),
                                "change_requests": _strings(args.get("change_requests"))}
            return T.ToolResult("report received", data={"report_status": args.get("status")})
        return AgentConfig(tools=list(SUB_TOOLS), system=self.sub_system, effort=member.task.effort,
                           turn_max_tokens=SUB_TURN_MAX_TOKENS, turn_reasoning_cap=6144, turn_answer_reserve=9216,
                           max_turns=self.sub_max_turns, token_budget=self.sub_token_budget,
                           compact_at_tokens=self.sub_compact_at_tokens,
                           deadline_s=self.sub_deadline_s, write_scope=list(member.task.owns),
                           extra_tools={**self.extra_tools,
                                        "submit_report": ExtraTool(REPORT_TOOL, submit, ends_loop=True)})

    def _run_member(self, member: Member, first_message: str, history: Optional[List[Dict[str, Any]]]) -> None:
        holder: Dict[str, Any] = {}
        self.log.emit("member_started", member=member.task.name, agent_id=member.agent, effort=member.task.effort,
                      owns=member.task.owns, rework=member.reworks)
        try:
            result = run_agent(self.llm_for(member.agent), first_message, self._config(member, holder),
                               workspace=self.session.workspace, log=self.session.sink(member.agent),
                               role=member.agent, history=history, control=self.control)
            agent_status, tokens, turns = result.status, result.charged_tokens, result.turns
        except Exception as exc:  # one member's crash must not take the team down
            agent_status, tokens, turns = f"error: {type(exc).__name__}: {exc}", 0, 0
        report = holder.get("report") or {"status": "no_report", "summary": "", "open_issues": [],
                                          "change_requests": []}
        cancel = self.control.cancel
        checks = [] if cancel.is_set() else host_checks(self.session, member.task.acceptance, cancel)
        cancelled = cancel.is_set()
        if cancelled:
            agent_status = "cancelled"
        else:
            failures = sorted(f"{c['tool']} {c['path']}: {c['detail']}" for c in checks if not c["ok"])
            if member.last_failures is not None and failures and failures == member.last_failures:
                member.no_progress = True
            member.last_failures = failures
        files = []
        for path in member.task.owns:
            files.extend({"path": rel, "bytes": size} for rel, size in self.session.workspace.files()
                         if rel == path.rstrip("/") or (path.endswith("/") and rel.startswith(path)))
        member.report = dict(report, name=member.task.name, agent_status=agent_status, turns=turns, tokens=tokens,
                             host_checks=checks, checks_cancelled=cancelled, files=files,
                             reworks=member.reworks, no_progress=member.no_progress)
        self.log.emit("member_report", member=member.task.name, agent_id=member.agent, report=member.report)

    def _run_parallel(self, jobs: List[tuple]) -> None:
        threads = [threading.Thread(target=self._run_member, args=job, daemon=True,
                                    name=f"{self.session.id}-{job[0].agent}") for job in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    # ------------------------------------------------------------------ waves
    def spawn(self, order: WorkOrder) -> Dict[str, Any]:
        self.orders.append(order)
        shared_reads = shared_read_files(order, self.session.workspace)
        ws_files = sorted(rel for rel, _ in self.session.workspace.files())
        jobs = []
        for task in order.tasks:
            base = agent = f"sub_{task.name}"
            suffix = max(2, len(self.orders))
            while agent in self._used_agents:
                agent = f"{base}_{suffix}"
                suffix += 1
            self._used_agents.add(agent)
            member = Member(task=task, agent=agent)
            self.members[task.name] = member
            jobs.append((member, sub_prompt(order, task, shared_reads=shared_reads, workspace_files=ws_files), None))
        self.log.emit("wave_started", kind="spawn", members=[t.name for t in order.tasks],
                      agent_ids={m.task.name: m.agent for m, _, _ in jobs})
        self._run_parallel(jobs)
        return self.wave_summary([t.name for t in order.tasks])

    def send_back(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        errors, jobs = [], []
        for item in items:
            name, feedback = item.get("name"), str(item.get("feedback", "")).strip()
            member = self.members.get(name)
            if member is None:
                errors.append(f"no team member named {name!r}")
            elif not feedback:
                errors.append(f"{name}: feedback is empty; say exactly what to fix")
            elif member.no_progress:
                errors.append(f"{name}: no progress after the last rework (same failure twice); take it over yourself")
            elif member.reworks >= MAX_REWORK:
                errors.append(f"{name}: already sent back {MAX_REWORK} times; take it over yourself")
            else:
                jobs.append((member, feedback))
        if errors or not jobs:
            return {"ok": False, "errors": errors or ["nothing to send back"]}
        runs = []
        for member, feedback in jobs:
            member.reworks += 1
            history = self.session.rebuild_messages(member.agent)
            message = ("COORDINATOR FEEDBACK (rework " f"{member.reworks}/{MAX_REWORK}):\n{feedback[:4000]}\n\n"
                       "Fix this, re-run your checks, then call submit_report again.")
            runs.append((member, message, history))
        self.log.emit("wave_started", kind="send_back", members=[m.task.name for m, _, _ in runs],
                      agent_ids={m.task.name: m.agent for m, _, _ in runs})
        self._run_parallel(runs)
        return dict(self.wave_summary([m.task.name for m, _, _ in runs]), ok=True)

    def wave_summary(self, names: List[str]) -> Dict[str, Any]:
        """The members' reports plus every team check re-run together (cross-member breakage shows up here)."""
        all_checks = [c for m in self.members.values() for c in m.task.acceptance]
        unique = sorted(
            [dict(t) for t in {tuple(sorted(c.items())) for c in all_checks}],
            key=lambda c: (c["path"], c["tool"]),
        )
        cancel = self.control.cancel
        team_checks = None
        # A single-member wave cannot suffer cross-member breakage; reuse the checks that member just passed/failed.
        if not cancel.is_set() and len(self.members) == 1:
            sole = next(iter(self.members.values()))
            if sole.task.name in names and not sole.report.get("checks_cancelled"):
                by_key = {(c["tool"], c["path"]): dict(c) for c in sole.report.get("host_checks") or []}
                if len(by_key) == len(unique) and all((c["tool"], c["path"]) in by_key for c in unique):
                    team_checks = [by_key[(c["tool"], c["path"])] for c in unique]
        if team_checks is None:
            team_checks = [] if cancel.is_set() else host_checks(
                self.session, unique, cancel, parallel=len(unique) > 1)
        cancelled = cancel.is_set()
        summary = {"reports": [self.members[n].report for n in names], "team_checks": team_checks,
                   "cancelled": cancelled,
                   "all_passed": not cancelled and bool(team_checks) and all(c["ok"] for c in team_checks)}
        self.log.emit("wave_finished", members=names, all_passed=summary["all_passed"],
                      team_checks=team_checks, cancelled=cancelled)
        return summary


def format_summary(summary: Dict[str, Any]) -> str:
    """What the coordinator reads after a wave: compact, host facts first, no sub-agent thinking."""
    lines = []
    for r in summary["reports"]:
        checks = "; ".join(f"{c['tool']} {c['path']}: {'PASS' if c['ok'] else 'FAIL'}"
                           + (f" ({c['detail']})" if c["detail"] else "") for c in r["host_checks"]) or "none"
        files = ", ".join(f"{f['path']} ({f['bytes']} B)" for f in r["files"]) or "no files"
        lines.append(f"## {r['name']} - reported {r['status']}" + (" - NO PROGRESS" if r.get("no_progress") else "")
                     + (f" - stopped: {r['agent_status']}" if r["agent_status"] != "done" else ""))
        if r.get("checks_cancelled"):
            checks += " (remaining checks skipped after Stop)"
        lines.append(f"Host checks: {checks}")
        lines.append(f"Files: {files}")
        if r["summary"]:
            lines.append(f"Their summary: {r['summary']}")
        if r["open_issues"]:
            lines.append("Open issues: " + "; ".join(r["open_issues"]))
        if r["change_requests"]:
            lines.append("Change requests: " + "; ".join(r["change_requests"]))
    team = "; ".join(f"{c['tool']} {c['path']}: {'PASS' if c['ok'] else 'FAIL'}" for c in summary["team_checks"])
    if summary.get("cancelled"):
        lines.append(f"\nTeam checks: {team or 'none'} (remaining checks skipped after Stop).")
        return "\n".join(lines)
    lines.append(f"\nAll checks re-run together by the host: {team or 'none'}")
    lines.append("ALL PASSED" if summary["all_passed"] else "NOT ALL PASSED - fix, send back, or report honestly.")
    return "\n".join(lines)
