"""Work orders from the coordinator to sub-agents, and the host's review of them (Phase 2-3).

The coordinator dispatches with ONE call carrying 1-4 tasks. The host - not the model - decides whether the
order is admissible, and answers every rejection with short, specific reasons the model can fix:
  * 1..max_subagents tasks (4), unique simple names, a non-empty goal;
  * effort is low, high or xhigh (the local template knows no other level; "medium" is named explicitly);
  * each task owns the files/folders it may write; ownership never overlaps between tasks (a folder overlaps
    every file inside it), never includes the shared brief file, and every path stays inside the task folder;
  * each task states at least one acceptance check the host will run itself (run_tests / check_web /
    run_python on a file), on a file that task owns or that already exists;
  * only the coordinator may dispatch (sub-agents do not even have the tool; this is the second lock),
    and only a limited number of waves per message.

The shared brief (interfaces, style, units, timeline ...) is a real file the coordinator writes first; every
sub-agent receives it verbatim at the start of its first message, so all siblings share that prompt prefix.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Dict, List, Optional, Tuple

from .workspace import Workspace, WorkspaceError

SUB_EFFORTS = ("low", "high", "xhigh")
ACCEPTANCE_TOOLS = ("run_tests", "check_web", "run_python")
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,15}$")
MAX_GOAL_CHARS = 4000
MAX_BRIEF_CHARS = 12000
MAX_SHARED_READ_BYTES = 24 * 1024

SPAWN_TOOL = {"type": "function", "function": {
    "name": "spawn_subagents",
    "description": ("Hand 1-4 independent jobs to sub-agents that work in parallel. First write the shared brief "
                    "(interfaces, conventions, data formats) to a file and pass it as brief_file. Each job owns the "
                    "files it may write (no overlap between jobs). Use only run_tests, check_web, or run_python "
                    "in acceptance. Valid effort values are ONLY \"low\", \"high\", or \"xhigh\" (never \"medium\"). "
                    "List shared reference files under reads so small common files can be included."),
    "parameters": {"type": "object", "additionalProperties": False, "required": ["brief_file", "tasks"],
                   "properties": {
                       "brief_file": {"type": "string", "description": "path of the shared brief you wrote"},
                       "tasks": {"type": "array", "description": (
                           "1-4 objects: {\"name\": short_id, \"goal\": text (under 4000 chars), \"owns\": [paths or folders/], "
                           "\"acceptance\": [{\"tool\": \"run_tests|check_web|run_python\", \"path\": file}], "
                           "\"effort\": \"low|high|xhigh\" (ONLY these three), \"reads\": [optional paths]}")}}}}}


@dataclass
class Policy:
    max_subagents: int = 4
    max_waves: int = 3


@dataclass
class SubTask:
    name: str
    goal: str
    owns: List[str]
    acceptance: List[Dict[str, str]]
    effort: str
    reads: List[str] = field(default_factory=list)


@dataclass
class WorkOrder:
    brief_file: str
    brief: str
    tasks: List[SubTask]


def _norm(workspace: Workspace, raw: Any, what: str) -> Tuple[Optional[str], Optional[str]]:
    """A workspace-relative path; a trailing '/' marks a folder. Returns (path, error)."""
    if not isinstance(raw, str) or not raw.strip():
        return None, f"{what} must be a non-empty path"
    folder = raw.strip().endswith("/")
    try:
        parts = workspace._parts(raw.strip().rstrip("/") or ".")
    except WorkspaceError as exc:
        return None, f"{what} {raw!r}: {exc}"
    if not parts:
        return None, f"{what} cannot be the whole task folder"
    return "/".join(parts) + ("/" if folder else ""), None


def _overlaps(a: str, b: str) -> bool:
    a_dir, b_dir = a.endswith("/"), b.endswith("/")
    a_path, b_path = a.rstrip("/"), b.rstrip("/")
    if a_path == b_path:
        return True
    if a_dir and b_path.startswith(a_path + "/"):
        return True
    if b_dir and a_path.startswith(b_path + "/"):
        return True
    return False


def covers(owns: List[str], path: str) -> bool:
    """Whether a normalized file path lies inside a task's ownership."""
    return any(_overlaps(o, path) and (not path.endswith("/") or o.endswith("/")) for o in owns)


def review(order: Dict[str, Any], workspace: Workspace, *, caller_role: str, waves_used: int,
           policy: Optional[Policy] = None) -> Tuple[Optional[WorkOrder], List[str]]:
    """Validate a spawn_subagents call. Returns (order, []) when admissible, else (None, reasons)."""
    policy = policy or Policy()
    if caller_role != "main":
        return None, ["only the coordinator can dispatch sub-agents; finish your own job and submit a report"]
    if waves_used >= policy.max_waves:
        return None, [f"the dispatch limit ({policy.max_waves} waves) is used up; integrate and finish yourself"]
    errors: List[str] = []

    brief_file, error = _norm(workspace, order.get("brief_file"), "brief_file")
    brief = ""
    if error:
        errors.append(error)
    else:
        try:
            brief = workspace.read_text(brief_file)
        except WorkspaceError as exc:
            errors.append(f"brief_file: {exc} (write the shared brief first)")
        if brief and len(brief) > MAX_BRIEF_CHARS:
            errors.append(f"brief_file is {len(brief)} characters; keep it under {MAX_BRIEF_CHARS}")
        if not brief.strip() and not errors:
            errors.append("brief_file is empty")

    raw_tasks = order.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        return None, errors + ["tasks must be a list of 1 to 4 jobs"]
    if len(raw_tasks) > policy.max_subagents:
        errors.append(f"at most {policy.max_subagents} sub-agents at a time; you asked for {len(raw_tasks)}")

    tasks: List[SubTask] = []
    names = set()
    for i, raw in enumerate(raw_tasks[:policy.max_subagents], 1):
        label = f"task {i}"
        if not isinstance(raw, dict):
            errors.append(f"{label} must be an object")
            continue
        name = raw.get("name")
        if not isinstance(name, str) or not _NAME.match(name):
            errors.append(f"{label}: name must be a short lowercase id like 'ui' or 'level2'")
            name = f"task{i}"
        elif name in names:
            errors.append(f"{label}: name {name!r} is used twice")
        names.add(name)
        label = f"task '{name}'"
        unknown = sorted(set(raw) - {"name", "goal", "owns", "acceptance", "effort", "reads"})
        if unknown:
            errors.append(f"{label}: unknown field(s) {unknown}")
        goal = raw.get("goal")
        if not isinstance(goal, str) or not goal.strip():
            errors.append(f"{label}: goal is missing")
            goal = ""
        elif len(goal) > MAX_GOAL_CHARS:
            errors.append(f"{label}: goal is too long (keep under {MAX_GOAL_CHARS} characters; details go in the brief)")
        effort = raw.get("effort", "high")
        if effort == "medium":
            errors.append(f"{label}: effort 'medium' does not exist on this model; use low, high or xhigh")
        elif effort not in SUB_EFFORTS:
            errors.append(f"{label}: effort must be low, high or xhigh")
        owns: List[str] = []
        raw_owns = raw.get("owns")
        if not isinstance(raw_owns, list) or not 1 <= len(raw_owns) <= 20:
            errors.append(f"{label}: owns must list 1-20 files or folders it will write")
            raw_owns = []
        for item in raw_owns:
            path, error = _norm(workspace, item, f"{label} owns")
            if error:
                errors.append(error)
            elif brief_file and _overlaps(path, brief_file):
                errors.append(f"{label}: the shared brief {brief_file} is read-only for sub-agents")
            else:
                owns.append(path)
        acceptance: List[Dict[str, str]] = []
        raw_acc = raw.get("acceptance")
        if not isinstance(raw_acc, list) or not raw_acc:
            errors.append(f"{label}: acceptance is missing; name at least one check the host will run "
                          f"({', '.join(ACCEPTANCE_TOOLS)} on a file)")
            raw_acc = []
        for check in raw_acc:
            if not isinstance(check, dict) or check.get("tool") not in ACCEPTANCE_TOOLS:
                errors.append(f"{label}: each acceptance check needs tool one of {list(ACCEPTANCE_TOOLS)} and a path")
                continue
            path, error = _norm(workspace, check.get("path"), f"{label} acceptance path")
            if error:
                errors.append(error)
                continue
            exists = True
            try:
                workspace.resolve(path, must_exist=True)
            except WorkspaceError:
                exists = False
            if not covers(owns, path) and not exists:
                errors.append(f"{label}: acceptance file {path} is neither owned by this task nor already present")
                continue
            acceptance.append({"tool": check["tool"], "path": path})
        reads: List[str] = []
        raw_reads = raw.get("reads")
        if raw_reads is None:
            raw_reads = []
        if not isinstance(raw_reads, list):
            errors.append(f"{label}: reads must be a list of paths")
            raw_reads = []
        for item in raw_reads:
            path, error = _norm(workspace, item, f"{label} reads")
            if error:
                errors.append(error)
            else:
                reads.append(path)
        tasks.append(SubTask(name=name, goal=(goal or "").strip(), owns=owns, acceptance=acceptance,
                             effort=effort if effort in SUB_EFFORTS else "high", reads=reads))

    for i, a in enumerate(tasks):
        for b in tasks[i + 1:]:
            for pa in a.owns:
                for pb in b.owns:
                    if _overlaps(pa, pb):
                        errors.append(f"tasks '{a.name}' and '{b.name}' both own {pa if len(pa) <= len(pb) else pb}; "
                                      "give every file exactly one owner")
    if errors:
        return None, errors
    return WorkOrder(brief_file=brief_file, brief=brief, tasks=tasks), []


def shared_read_files(order: WorkOrder, workspace: Workspace) -> Dict[str, str]:
    """Read common UTF-8 files once, in stable order, with a combined size limit."""
    if not order.tasks:
        return {}
    paths = set.intersection(*(set(task.reads) for task in order.tasks))
    paths.discard(order.brief_file)
    remaining = MAX_SHARED_READ_BYTES
    contents = {}
    for path in sorted(paths):
        if path.endswith("/"):
            continue
        try:
            contents[path] = workspace.read_text(path, max_bytes=remaining)
        except (WorkspaceError, OSError):
            continue  # The per-job path hint remains available for this file.
        remaining -= len(contents[path].encode("utf-8"))
    return contents


def sub_prompt(order: WorkOrder, task: SubTask, *, shared_reads: Optional[Dict[str, str]] = None,
               workspace_files: Optional[List[str]] = None) -> str:
    """First message for a sub-agent. The shared part comes first and is identical for all siblings."""
    shared = ("You are one member of a small team. Below is the SHARED BRIEF every member received, word for "
              f"word (file {order.brief_file}, read-only for you).\n\n=== SHARED BRIEF ===\n{order.brief.rstrip()}\n"
              "=== END OF SHARED BRIEF ===\n\n")
    if workspace_files:
        shown = workspace_files[:40]
        extra = f" (+{len(workspace_files) - len(shown)} more)" if len(workspace_files) > len(shown) else ""
        shared += f"Current workspace files: {', '.join(shown)}{extra}\n\n"
    checks = "\n".join(f"- {c['tool']} {c['path']}" for c in task.acceptance)
    shared_reads = shared_reads or {}
    shared += "".join(f"=== SHARED REFERENCE: {path} ===\n{content}\n=== END SHARED REFERENCE ===\n\n"
                      for path, content in shared_reads.items())
    paths = [path for path in task.reads if path != order.brief_file and path not in shared_reads]
    reads = ("\nUseful files to read first: " + ", ".join(paths)) if paths else ""
    return (shared + f"YOUR JOB ({task.name}):\n{task.goal}\n\nYou may write ONLY these files/folders: "
            f"{', '.join(task.owns)}{reads}\n\nThe host will check your work with:\n{checks}\n"
            "Run those checks yourself before you finish, then call submit_report.")
