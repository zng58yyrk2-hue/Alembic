"""The Ultra coordinator - the "main brain" (Phase 2-6).

It is the Phase 1 agent loop with a coordinator's role: the solo tools, plus
  spawn_subagents  one reviewed work order -> a wave of up to 4 sub-agents -> a host-checked summary
  send_back        rework for named members, continuing their conversations
  load_playbook    a short checklist for a way of working (returned as a tool result, so the cached prompt
                   prefix stays untouched)
The coordinator decides for itself whether to split. The host enforces the limits: work-order review, at
most ``max_waves`` dispatch/send-back rounds per message, a reserved scheduler slot for the coordinator while
its team works, condensing its context when it grows, and stop/pause reaching every member.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

from . import tools as T
from .agent_loop import SOLO_TOOLS, AgentConfig, ExtraTool, RunControl, fast_work_message, run_agent
from .dispatch import SPAWN_TOOL, Policy, review
from .sessions import Session
from .team import SUB_SYSTEM, Team, format_summary
from .web_search import web_tools as default_web_tools, web_turn_prompt, with_web_prompt

MAIN_SYSTEM = """You are the coordinator of a small local engineering team on an offline Mac. You own the task
folder and the final answer. Work like this:
1. Answer a simple question directly, with zero workers. Handle small or medium jobs directly when practical,
   favoring the deliverable and its essential checks over temporary trial files; still honor explicit requests for parallel work.
2. For larger builds, look for substantial pieces with their own deliverables and checks. If two or more
   can proceed once interfaces are fixed, dispatch the independent work before implementing those pieces.
   Imports between modules or a single final output file can share a contract. Group tiny pieces together.
   Keep your first turn brief: inspect files, set a short plan, or start writing/dispatching right away instead of designing every detail in your head.
3. Call update_todo, load the relevant playbook, then write a short shared brief and the common interfaces
   or scene skeleton. Call spawn_subagents with 1-4 jobs, distinct owned files and runnable acceptance checks.
   Keep glue and final verification yourself. For one self-contained page, workers can write separate source
   fragments; assemble_files joins them in order into the requested page. Batch independent reads or web searches
   in one turn, up to six calls. Put writes and checks that depend on them in execution order.
4. Read the summary: host checks are facts, member summaries are claims. Use send_back with specific feedback,
   or fix small things yourself.
5. Integrate, run every check yourself, then reply WITHOUT a tool call. That reply is the final answer: what was
   built, where, and what was verified. Never claim a check that did not pass."""

PLAYBOOKS: Dict[str, str] = {
    "solo": ("SOLO: do it yourself. Right for questions, short answers, a small edit, or inseparable logic "
             "(one state machine, one formula). Plan in update_todo, build, verify with tools, answer."),
    "split_modules": (
        "SPLIT MODULES: 1) Write BRIEF.md: purpose, file layout, every function/class signature shared between "
        "parts, data shapes, error rules, naming. Write the small common interface first. 2) Give each member one module + its own unit test file "
        "(acceptance: run_tests on that test). 3) Keep integration (main entry, glue) for yourself. 4) After the "
        "wave, run all tests together; send back with the exact failing test and message."),
    "parallel_attempts": (
        "PARALLEL ATTEMPTS (hard single answers: math, tricky algorithms): 1) BRIEF.md states the exact question "
        "and the required output format. 2) 2-3 members solve independently, each in its own file with a script "
        "that prints its answer and checks it on small cases (acceptance: run_python on that script). 3) Compare "
        "answers; trust agreement backed by checks, investigate disagreement yourself."),
    "maker_checker": (
        "MAKER-CHECKER: one member builds the code; another owns ONLY the test file and writes adversarial tests "
        "from the brief (edge cases, invalid input). Acceptance for both: run_tests on the checker's file. Send "
        "the builder the failing tests."),
    "web_scenes": (
        "WEB SCENES: Write the shared timeline/rendering skeleton and a brief specifying scene IDs, coordinates, "
        "time units and fragment format. Dispatch scene groups to distinct files with independent checks. "
        "Keep controls, transitions and integration yourself. For one standalone HTML file, write opening/closing "
        "fragments and call assemble_files with the ordered paths, then check_web and check_visual on the result."),
    "report": (
        "LONG REPORT: 1) BRIEF.md has the outline, audience, terminology, and a table of every number used. "
        "2) Each member owns section files (sections/NN-name.md) plus a small run_python script that checks the "
        "numbers it cites. 3) You assemble, remove contradictions, and verify every number against the table. "
        "Offline: mark facts you cannot verify as unverified."),
}

PLAYBOOK_TOOL = {"type": "function", "function": {
    "name": "load_playbook", "description": "Get the checklist for a way of working: " + ", ".join(PLAYBOOKS),
    "parameters": {"type": "object", "additionalProperties": False, "required": ["name"],
                   "properties": {"name": {"type": "string", "enum": list(PLAYBOOKS)}}}}}

SEND_BACK_TOOL = {"type": "function", "function": {
    "name": "send_back",
    "description": "Ask team members to rework, with exact feedback (failing check, file, expected behaviour).",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {
        "items": {"type": "array", "description": "list of {\"name\": member, \"feedback\": what to fix}"}}}}}


@dataclass
class UltraSettings:
    policy: Policy = field(default_factory=Policy)
    main_effort: str = "high"
    main_max_turns: int = 200
    compact_at_tokens: Optional[int] = 55000
    sub_max_turns: int = 60
    sub_token_budget: Optional[int] = 60000
    sub_deadline_s: Optional[float] = None
    max_team_nudges: int = 2
    first_turn_effort: Optional[str] = None
    first_turn_reasoning_cap: Optional[int] = None
    sub_compact_at_tokens: Optional[int] = 35000


_TEAM_NEGATION_RE = re.compile(
    r"(?:"
    r"(?:不要|别|不用|不必|不需要|无需|禁止)\s*(?:开团|组队|派(?:人|出|几个)?小弟|叫(?:人|几个)?小弟|用小弟|用团队|分工)"
    r"|\b(?:do\s+not|don't|never|no|without)\s+(?:use\s+|spawn\s+|dispatch\s+|delegate\s+to\s+)?"
    r"(?:a\s+)?(?:sub-?agents?|workers?|team)\b"
    r")",
    re.I,
)
_TEAM_REQUEST_RE = re.compile(
    r"(?:"
    r"(?:开团|组队|派(?:几个|一下|出|一些|人)?小弟|叫(?:几个|一些|上|人)?小弟|让(?:几个|多个)?小弟"
    r"|分(?:工|派)给小弟|用团队(?:模式|分工|来?做)|启动团队|开启团队)"
    r"|\b(?:spawn\s+(?:a\s+)?(?:team|sub-?agents?|workers?)"
    r"|use\s+(?:a\s+)?(?:sub-?agents?|team\s+of\s+workers?|workers?)"
    r"|dispatch\s+(?:sub-?agents?|workers?)"
    r"|delegate\s+(?:this\s+|work\s+)?to\s+(?:sub-?agents?|workers?)"
    r"|split\s+(?:this|the\s+work|tasks?)\s+(?:across|among|between)\s+(?:sub-?agents?|workers?))\b"
    r")",
    re.I,
)


def user_requested_team(text: str) -> bool:
    """True only when the user explicitly asks to spawn sub-agents / use a team (and does not negate it)."""
    if not isinstance(text, str) or not text.strip():
        return False
    if _TEAM_NEGATION_RE.search(text):
        return False
    return bool(_TEAM_REQUEST_RE.search(text))


def _evidence(team_checks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"tool": c["tool"], "ok": c["ok"], "target": c["path"],
             "detail": f" ({c['detail']}) [team check]" if c["detail"] else " [team check]"} for c in team_checks]


def visual_tools(team: Team) -> Dict[str, ExtraTool]:
    """check_visual for agents: real screenshots through the sandboxed browser; the visual reviewer only
    when the model's vision is on. Images never enter the agent's own context."""
    from .visual import browser_capturer, check_visual_tool
    llm = team.llm_for("visual_review")
    vision = llm if getattr(getattr(llm, "client", llm), "vision_enabled", False) else None
    tool = check_visual_tool(browser_capturer(), vision)
    return {"check_visual": ExtraTool(tool["spec"], tool["handler"])}


def main_config(team: Team, settings: UltraSettings, *, require_team: bool = False,
                extra_tools: Optional[Dict[str, ExtraTool]] = None,
                system: str = MAIN_SYSTEM) -> AgentConfig:
    state = {"rounds": 0, "nudges": 0}

    def spawn(args: Dict[str, Any], ctx: T.ToolContext) -> T.ToolResult:
        order, errors = review(args, ctx.workspace, caller_role="main", waves_used=state["rounds"],
                               policy=settings.policy)
        if errors:
            team.log.emit("dispatch_refused", reasons=errors)
            return T.ToolResult("[REFUSED] The work order was not accepted:\n" + "\n".join(f"- {e}" for e in errors),
                                ok=False, data={"refused": errors})
        state["rounds"] += 1
        team.log.emit("dispatch_accepted", round=state["rounds"],
                      members=[{"name": t.name, "effort": t.effort, "owns": t.owns} for t in order.tasks])
        summary = team.spawn(order)
        return T.ToolResult(format_summary(summary), ok=summary["all_passed"] or summary["cancelled"],
                            data={"round": state["rounds"], "all_passed": summary["all_passed"],
                                  "cancelled": summary["cancelled"],
                                  "evidence": _evidence(summary["team_checks"])})

    def send_back(args: Dict[str, Any], ctx: T.ToolContext) -> T.ToolResult:
        items = args.get("items")
        if not isinstance(items, list) or not items or not all(isinstance(i, dict) for i in items):
            return T.ToolResult("[REFUSED] items must be a list of {name, feedback}", ok=False)
        if state["rounds"] >= settings.policy.max_waves:
            return T.ToolResult(f"[REFUSED] the limit of {settings.policy.max_waves} team rounds is used up; "
                                "finish the work yourself", ok=False, data={"refused": "round limit"})
        result = team.send_back(items)
        if not result.get("ok"):
            return T.ToolResult("[REFUSED]\n" + "\n".join(f"- {e}" for e in result["errors"]), ok=False,
                                data={"refused": result["errors"]})
        state["rounds"] += 1
        return T.ToolResult(format_summary(result), ok=result["all_passed"] or result["cancelled"],
                            data={"round": state["rounds"], "all_passed": result["all_passed"],
                                  "cancelled": result["cancelled"],
                                  "evidence": _evidence(result["team_checks"])})

    def playbook(args: Dict[str, Any], ctx: T.ToolContext) -> T.ToolResult:
        name = args.get("name")
        team.log.emit("playbook", name=name)
        return T.ToolResult(PLAYBOOKS[name], data={"playbook": name})

    def before_finish(_answer: str, _turn: int) -> Optional[str]:
        if state["rounds"] > 0 or state["nudges"] >= settings.max_team_nudges:
            return None
        state["nudges"] += 1
        team.log.emit("team_required_nudge", attempt=state["nudges"], max_attempts=settings.max_team_nudges)
        return ("[HOST NOTE] The user explicitly requested team collaboration on this turn, but you have not "
                "called spawn_subagents yet. Before answering, write a concise BRIEF.md (and shared "
                "interface/skeleton if needed) and call spawn_subagents with 1-4 independent jobs and runnable "
                "acceptance checks, then integrate and verify the result.")

    return AgentConfig(tools=list(SOLO_TOOLS), system=system, effort=settings.main_effort,
                       limit_handover=True, max_turns=settings.main_max_turns, compact_at_tokens=settings.compact_at_tokens,
                       first_turn_effort=settings.first_turn_effort,
                       first_turn_reasoning_cap=settings.first_turn_reasoning_cap,
                       before_finish=before_finish if require_team else None,
                       extra_tools={**visual_tools(team),
                                    **(extra_tools or {}),
                                    "spawn_subagents": ExtraTool(SPAWN_TOOL, spawn),
                                    "send_back": ExtraTool(SEND_BACK_TOOL, send_back),
                                    "load_playbook": ExtraTool(PLAYBOOK_TOOL, playbook)})


def run_ultra(core, session: Session, text: str, control: RunControl,
              settings: Optional[UltraSettings] = None) -> Dict[str, Any]:
    """Core runner for mode 'ultra'."""
    from .max_mode import run_parallel_attempts

    settings = settings or getattr(core, "ultra_settings", None) or UltraSettings()
    effort = getattr(control, "effort", None)
    is_max = effort == "max"
    if is_max:
        settings = replace(settings, main_effort="xhigh", first_turn_effort=None,
                           policy=replace(settings.policy, max_waves=max(settings.policy.max_waves, 4)))
    elif effort:  # the user's pick sets the coordinator; sub-agents keep their dispatch
        settings = replace(settings, main_effort=effort, first_turn_effort=None)
    require_team = (False if is_max else bool(getattr(control, "require_team", False)) or user_requested_team(text))
    web = bool(getattr(control, "web_search", False))
    extra_web = (core.web_tools() if hasattr(core, "web_tools") else default_web_tools()) if web else {}
    history = session.rebuild_messages("main")
    main_system, text = web_turn_prompt(MAIN_SYSTEM, history, text, web)
    sub_system = with_web_prompt(SUB_SYSTEM)
    owner = f"{session.id}:main"
    scheduler = getattr(core, "scheduler", None)
    reserved_slot = scheduler.reserve(owner, allow_shared=True) if scheduler is not None else None
    try:
        attempt_names: List[str] = []
        judge_context = None
        if is_max:
            from .visual import browser_capturer, check_visual_tool
            v_llm = core.llm_for(session, "visual_review", "sub")
            vision = v_llm if getattr(getattr(v_llm, "client", v_llm), "vision_enabled", False) else None
            v_tool = check_visual_tool(browser_capturer(), vision)
            visual_extra = {"check_visual": ExtraTool(v_tool["spec"], v_tool["handler"])}
            judge_context, attempt_names, fatal_error = run_parallel_attempts(
                core, session, text, control, prior_history=history, web=web, extra_tools=visual_extra)
            if control.cancel.is_set():
                return {"status": "cancelled", "members": len(attempt_names)}
            if fatal_error:
                return {"status": "error", "error": fatal_error, "members": len(attempt_names)}
        team = Team(session, lambda agent: core.llm_for(session, agent, "sub"), control,
                    sub_max_turns=settings.sub_max_turns, sub_token_budget=settings.sub_token_budget,
                    sub_deadline_s=settings.sub_deadline_s, sub_system=sub_system,
                    sub_compact_at_tokens=settings.sub_compact_at_tokens)
        team.extra_tools = {**visual_tools(team), **extra_web}
        result = run_agent(core.llm_for(session, "main", "main"), fast_work_message(text, control),
                           main_config(team, settings, require_team=require_team, extra_tools=extra_web,
                                       system=main_system),
                           workspace=session.workspace, log=session.sink("main"), role="main", history=history,
                           control=control, turn_context=judge_context,
                           attachments=getattr(control, "attachments", None))
        all_members = sorted(set(attempt_names) | set(team.members))
        session.append("answer", agent="main", text=result.answer, ledger=result.ledger(), status=result.status,
                       team=all_members)
        return {"status": result.status, "error": result.error, "members": len(all_members)}
    finally:
        if reserved_slot is not None:
            scheduler.release_reservation(owner)

