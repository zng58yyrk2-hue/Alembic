"""Unattended real-model run of a harness task set (Phase 1-5 / 2-8 acceptance, plus extra tasks).

Starts the model the only allowed way (LMStudioCoordinator + IsolatedLlamaServer + memory watchdog + orphan
guard), runs every task through the harness core (solo or ultra, one shared slot scheduler with memory gears),
grades the results host-side with checks the model never sees, and writes everything to a new folder
eval/results/overnight_<stamp>/ (summary.json, tasks/<id>.json, artifacts/<id>/, storyboards/). Progress is
saved after every task, so an interruption loses at most the task in flight.

    python3 -I scripts/overnight_eval.py                                   # all tasks, long-context server
    python3 -I scripts/overnight_eval.py --only s01_primes,u03_simple --ctx-size 196608
    python3 -I scripts/overnight_eval.py --dry-run-url http://127.0.0.1:PORT  # offline plumbing check, no model
"""
from __future__ import annotations

import argparse
import datetime
import fnmatch
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unicodedata
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness import tools as T  # noqa: E402
from src.harness.agent_loop import AgentConfig  # noqa: E402
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.orchestrator import UltraSettings  # noqa: E402
from src.harness.scheduler import MemoryGovernor, SlotScheduler  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.harness.workspace import Workspace  # noqa: E402

DEFAULT_TASKS = ROOT / "eval/harness_tasks/overnight_v1.py"


def _json_value_matches(actual: Any, expected: Any, tol: float) -> bool:
    if isinstance(expected, (str, bool)):
        return isinstance(actual, type(expected)) and actual == expected
    return (isinstance(expected, (int, float)) and isinstance(actual, (int, float))
            and not isinstance(actual, bool) and abs(actual - expected) <= tol)


def load_tasks(path: Path) -> List[Dict[str, Any]]:
    spec = importlib.util.spec_from_file_location("harness_task_set", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.TASKS)


# ----------------------------------------------------------------------------------------------- grading
def _files(root: Path) -> List[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and not any(
        part.startswith(".") or part in ("_max", "_inputs") for part in p.relative_to(root).parts))


def _pick(root: Path, pattern: str) -> Optional[Path]:
    if "*" not in pattern:
        p = root / pattern
        return p if p.is_file() else None
    hits = [p for p in _files(root) if fnmatch.fnmatch(p.relative_to(root).as_posix(), pattern)
            or fnmatch.fnmatch(p.name, pattern)]
    return max(hits, key=lambda p: p.stat().st_size) if hits else None


def _scratch(work: Path) -> Tuple[tempfile.TemporaryDirectory, Workspace]:
    tmp = tempfile.TemporaryDirectory(prefix="grade_")
    dst = Path(tmp.name) / "w"
    shutil.copytree(work, dst, symlinks=False, ignore=shutil.ignore_patterns(".*", "__pycache__"))
    return tmp, Workspace(dst)


def _norm_answer_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").replace("\u2212", "-").lower()
    s = re.sub(r"(?<=\d)[,\u202f\u00a0 _](?=\d{3}(?!\d))", "", s)
    return re.sub(r"\s+", " ", s)


def _alts(item: str) -> List[str]:
    return [_norm_answer_text(a) for a in item.split("|")]


def grade(check: Dict[str, Any], work: Path, answer: str, team: List[str], out_dir: Path) -> Dict[str, Any]:
    kind = check["type"]
    res: Dict[str, Any] = {"type": kind}
    try:
        if kind in ("hidden_tests", "hidden_tests_glob"):
            tmp, ws = _scratch(work)
            with tmp:
                if kind == "hidden_tests":
                    (ws.root / check["file"]).write_text(check["code"], encoding="utf-8")
                    names = [check["file"]]
                else:
                    names = [p.relative_to(ws.root).as_posix() for p in _files(ws.root)
                             if fnmatch.fnmatch(p.name, check["pattern"])]
                if not names:
                    return dict(res, ok=False, detail="no test files found")
                runs = []
                for name in names:
                    r = T.execute("run_tests", T.ToolContext(ws, max_seconds=180.0), {"path": name, "timeout": 180})
                    runs.append({"file": name, "ok": r.ok, "summary": r.data.get("summary"), "text": r.text[:1500]})
                return dict(res, ok=all(r["ok"] for r in runs), runs=runs)
        if kind == "answer_has":
            # Full-width digits/minus/punctuation normalized via NFKC; thousands separators ignored as formatting.
            low = _norm_answer_text(answer)
            missing = [a for a in check.get("all", []) if not any(x in low for x in _alts(a))]
            any_ok = not check.get("any") or any(any(x in low for x in _alts(a)) for a in check["any"])
            return dict(res, ok=not missing and any_ok, missing=missing, any_ok=any_ok)
        if kind == "file_has":
            p = _pick(work, check["path"])
            if p is None:
                return dict(res, ok=False, detail=f"no file {check['path']}")
            text = p.read_text(encoding="utf-8", errors="replace")
            miss = [a for a in check.get("all", []) if a not in text]
            miss += [f"/{r}/" for r in check.get("regex_all", []) if not re.search(r, text)]
            bad = [f"/{r}/" for r in check.get("regex_none", []) if re.search(r, text)]
            return dict(res, ok=not miss and not bad, file=p.name, missing=miss, forbidden_found=bad)
        if kind == "run_output":
            tmp, ws = _scratch(work)
            with tmp:
                r = T.execute("run_python", T.ToolContext(ws, max_seconds=60.0), {"path": check["path"], "timeout": 60})
            return dict(res, ok=r.ok and check["expect"] in r.text, output=r.text[:800])
        if kind == "json_equals":
            p = _pick(work, check["path"])
            if p is None:
                return dict(res, ok=False, detail="file missing")
            got = json.loads(p.read_text(encoding="utf-8"))
            want, tol = check["value"], check.get("tol", 0.0)
            ok = isinstance(got, dict) and set(got) == set(want) and all(
                _json_value_matches(got[k], v, tol) for k, v in want.items())
            return dict(res, ok=ok, got=got)
        if kind == "web":
            p = _pick(work, check["path"])
            if p is None:
                return dict(res, ok=False, detail=f"no file {check['path']}")
            tmp, ws = _scratch(work)
            with tmp:
                r = T.execute("check_web", T.ToolContext(ws, max_seconds=120.0), {
                    "path": p.relative_to(work).as_posix(), "animated": bool(check.get("animated")),
                    "svg": bool(check.get("svg")), "required_ids": check.get("required_ids", [])})
            return dict(res, ok=r.ok, file=p.name, text=r.text[:1500])
        if kind == "team_size":
            # A requested team size is observational unless graded=True; a direct-answer task can require 0 workers.
            n = len(team)
            return dict(res, ok=check["min"] <= n <= check["max"], members=n, names=team,
                        graded=bool(check.get("graded", check["min"] == 0)))
        if kind == "storyboard":
            p = _pick(work, check["path"])
            if p is None:
                return dict(res, ok=False, detail="no page to film")
            return dict(res, **storyboard(
                p, check["times"], out_dir,
                width=int(check.get("width", 960)),
                height=int(check.get("height", 540)),
                no_scrollbars=bool(check.get("no_scrollbars", False)),
                clicks=tuple(tuple(c) for c in check.get("clicks", ())),
            ))
    except Exception as exc:  # a grader bug must not lose the task record
        return dict(res, ok=False, grader_error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-1500:])
    return dict(res, ok=False, detail="unknown check type")


def storyboard(page: Path, times: List[float], out_dir: Path, *, width: int = 960, height: int = 540,
               no_scrollbars: bool = False, clicks: Tuple[Tuple[int, str], ...] = ()) -> Dict[str, Any]:
    from src.verifiers import browser_capture as bc
    from src.verifiers.pixels import analyze_frames, contact_sheet
    result = bc.capture_html(page.read_text(encoding="utf-8", errors="replace"), width=width, height=height,
                             frame_times_ms=tuple(int(t * 1000) for t in times), clicks=clicks, clock="real",
                             timeout_s=max(30.0, max(times) + 20.0))
    info: Dict[str, Any] = {"capture_ok": result.ok, "reason": result.reason, "frames": len(result.frames),
                            "layout": result.layout}
    if not result.frames:
        return dict(info, ok=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    pngs = [f.png for f in result.frames]
    for f in result.frames:
        (out_dir / f"{page.stem}_{f.at_ms:05d}ms.png").write_bytes(f.png)
    (out_dir / f"{page.stem}_storyboard.png").write_bytes(contact_sheet(pngs, columns=3 if len(pngs) > 4 else 2))
    facts = analyze_frames(pngs, expect_motion=True)
    scrollbar_ok = True
    if no_scrollbars:
        layout = result.layout or {}
        scrollbar_ok = bool(result.layout) and not layout.get("has_h_scroll") and not layout.get("has_v_scroll")
        info["scrollbar_ok"] = scrollbar_ok
    return dict(info, ok=result.ok and len(pngs) == len(times) and facts["passed"] and scrollbar_ok,
                pixel_problems=facts["problems"],
                page_errors=[e[:200] for e in (result.errors or [])[:5]], sheet=f"{page.stem}_storyboard.png")


# ----------------------------------------------------------------------------------------------- metrics
def metrics(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    turns = [e for e in events if e["type"] == "model_turn"]
    by_agent: Dict[str, Dict[str, Any]] = {}
    for e in turns:
        a = by_agent.setdefault(e.get("agent", "?"), {"turns": 0, "max_prompt": 0, "prompt": 0, "cached": 0})
        a["turns"] += 1
        pt, ct = int(e.get("prompt_tokens") or 0), int(e.get("cached_tokens") or 0)
        a["prompt"] += pt
        a["cached"] += ct
        a["max_prompt"] = max(a["max_prompt"], pt)
    for a in by_agent.values():
        a["cache_hit"] = round(a["cached"] / a["prompt"], 3) if a["prompt"] else None
    fmt = [e for e in events if e["type"] == "format_error"]
    tools = [e for e in events if e["type"] == "tool_finished"]
    return {"model_turns": len(turns), "format_errors": len(fmt),
            "format_error_kinds": sorted({str(e.get("kind") or e.get("error") or "")[:80] for e in fmt}),
            "tool_calls": len(tools), "tool_failures": sum(1 for e in tools if not e.get("ok")),
            "tools_used": sorted({e.get("tool") for e in tools}),
            "compactions": sum(1 for e in events if e["type"] == "messages_replaced"),
            "dispatch_refused": sum(1 for e in events if e["type"] == "dispatch_refused"),
            "queue_waits": sum(1 for e in events if e["type"] == "scheduler" and e.get("event") == "waiting"),
            "agents": by_agent,
            "max_prompt_tokens": max((a["max_prompt"] for a in by_agent.values()), default=0)}


# ----------------------------------------------------------------------------------------------- run
class MemoryFeed:
    """Keeps the latest watchdog sample for the scheduler's memory gears, and a history for the report."""

    def __init__(self, monitor) -> None:
        self.monitor, self.latest, self.history, self.min_free, self.max_swapout = monitor, None, [], None, 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(1.0):
            for s in self.monitor.drain_samples():
                self.latest = s.gear_reading(time.monotonic())
                self.min_free = s.free_pct if self.min_free is None else min(self.min_free, s.free_pct)
                so = float(s.swapout_mib_s or 0.0)
                if so > self.max_swapout:
                    self.max_swapout = round(so, 2)
                self.history.append((round(time.time()), s.free_pct, round(s.server_rss_gib or 0.0, 2), round(so, 2)))

    def sample(self) -> Optional[Tuple[int, float]]:
        return self.latest

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(5)


def run_task(core: HarnessCore, task: Dict[str, Any], out: Path, abort: threading.Event,
             *, retry: bool = False, effort: Optional[str] = None) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"id": task["id"], "phase": task["phase"], "mode": task["mode"], "tags": task["tags"],
                           "effort": effort or task.get("effort"),
                           "started": datetime.datetime.now().isoformat(timespec="seconds")}
    sid = core.create_session(f"[overnight] {task['id']}", task["mode"])["id"]
    rec["session"] = sid
    session = core._session(sid)
    for rel, content in task["setup"].items():
        target = session.workspace.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    t0 = time.monotonic()
    rec["turns"] = []
    chosen_effort = effort or task.get("effort")
    for i, text in enumerate(task["turns"]):
        t_turn = time.monotonic()
        core.send_message(sid, text, effort=chosen_effort)
        status = None
        end = time.monotonic() + task["deadline_s"]
        while True:
            try:
                status = core.wait(sid, 5.0)["status"]
                break
            except TimeoutError:
                if abort.is_set() or time.monotonic() > end:
                    core.stop(sid)
                    try:
                        status = core.wait(sid, 120.0)["status"]
                    except TimeoutError:
                        status = "stuck_after_stop"
                    status = f"{'watchdog_abort' if abort.is_set() else 'deadline'}:{status}"
                    break
        rec["turns"].append({"index": i, "status": status, "wall_s": round(time.monotonic() - t_turn, 1)})
        if status != "done":
            break
    rec["wall_s"] = round(time.monotonic() - t0, 1)
    events = core.events(sid)
    answers = [e for e in events if e["type"] == "answer"]
    final = answers[-1] if answers else {}
    rec["answer"] = (final.get("text") or "")[:6000]
    rec["ledger"] = (final.get("ledger") or "")[:4000]
    rec["agent_status"] = final.get("status")
    team = list(final.get("team") or [])
    rec["team"] = team
    rec["metrics"] = metrics(events)
    work = session.workspace.root
    # A safety-stop retry is a fresh workspace. Never mix its artifacts or photographs with the first attempt.
    name = task["id"] + (".retry" if retry else "")
    rec["artifacts_dir"] = f"artifacts/{name}"
    rec["storyboards_dir"] = f"storyboards/{name}"
    art = out / rec["artifacts_dir"]
    shutil.copytree(work, art, ignore=shutil.ignore_patterns("__pycache__"))
    full_answer = final.get("text") or ""
    if not any(art.rglob("*.html")) and "```html" in full_answer.lower():  # a page delivered in the answer itself
        m = re.search(r"```html\s*\n(.*?)```", full_answer, re.S | re.I)
        if m:
            (art / "from_answer.html").write_text(m.group(1), encoding="utf-8")
    rec["checks"] = [grade(c, art, full_answer, team, out / rec["storyboards_dir"]) for c in task["checks"]]
    graded = [c for c in rec["checks"] if c.get("graded", True)]
    rec["passed"] = bool(graded) and all(c.get("ok") for c in graded) and rec["turns"][-1]["status"] == "done"
    rec["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default=str(DEFAULT_TASKS))
    ap.add_argument("--only", default="", help="comma list of task ids")
    ap.add_argument("--parallel", type=int, default=5)
    ap.add_argument("--ctx-size", type=int, default=262144)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--kv-type", default="q8_0")
    ap.add_argument("--max-restarts", type=int, default=3, help="restart the model after a safety stop")
    ap.add_argument("--restart-cool-s", type=float, default=120.0)
    ap.add_argument("--compact-at", type=int, default=0, help="0: 60%% of ctx")
    ap.add_argument("--cool-s", type=float, default=20.0, help="pause between tasks (fanless machine)")
    # Defaults measured on the 32 GB Mac (2026-12-08): with the server defaults (32 checkpoints, 8 GiB prompt cache)
    # free memory sank to 9-10% within 20 min and the swap guard stopped the run 4 times in 3 h; with 8 / 1024 MiB
    # it stayed >= 13% for 2.5 h of tasks with no stop.
    ap.add_argument("--checkpoints", type=int, default=8, help="--ctx-checkpoints (saved model states per slot)")
    ap.add_argument("--cache-ram", type=int, default=1024,
                    help="--cache-ram MiB for the server's in-RAM prompt cache; -1 keeps the server default (8 GiB)")
    ap.add_argument("--spec-type", default="ngram-mod",
                    help="--spec-type speculative decoding mode (default: ngram-mod; pass 'none' to disable)")
    ap.add_argument("--first-turn-effort", default="", choices=("", "low", "high", "xhigh", "off"),
                    help="optional reasoning effort override for turn 1 (1-6 tuning)")
    ap.add_argument("--first-turn-reasoning-cap", type=int, default=0,
                    help="optional turn-1 thinking token cap (0 uses default; 1-6 tuning)")
    ap.add_argument("--effort", default="", choices=("", "off", "low", "high", "xhigh", "max"),
                    help="optional per-message effort override for all tasks (e.g. 'max')")
    ap.add_argument("--dry-run-url", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tasks = load_tasks(Path(args.tasks))
    if args.only:
        wanted = [x.strip() for x in args.only.split(",") if x.strip()]
        tasks = [t for t in tasks if t["id"] in wanted]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else ROOT / f"eval/results/overnight_{stamp}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite {out}")
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    compact = args.compact_at or int(args.ctx_size * 0.6)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    first_effort = args.first_turn_effort or None
    first_cap = args.first_turn_reasoning_cap if args.first_turn_reasoning_cap > 0 else None
    summary: Dict[str, Any] = {"started": datetime.datetime.now().isoformat(timespec="seconds"), "git_head": head,
                               "server": {"parallel": args.parallel, "ctx_size": args.ctx_size, "checkpoints": args.checkpoints, "cache_ram_mib": args.cache_ram,
                                          "spec_type": args.spec_type, "vision": not args.no_vision, "kv": args.kv_type},
                               "agent_tuning": {"first_turn_effort": first_effort,
                                                "first_turn_reasoning_cap": first_cap},
                               "compact_at_tokens": compact, "tasks_file": str(args.tasks), "results": []}

    def save():
        tmp = out / "summary.tmp"
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out / "summary.json")

    save()
    store = SessionStore(out / "sessions") if args.dry_run_url else SessionStore()
    solo = AgentConfig(compact_at_tokens=compact, first_turn_effort=first_effort, first_turn_reasoning_cap=first_cap)
    ultra_compact = min(compact, 55000)
    ultra = UltraSettings(compact_at_tokens=ultra_compact, sub_compact_at_tokens=min(ultra_compact, 35000),
                          first_turn_effort=first_effort, first_turn_reasoning_cap=first_cap)

    pending = list(tasks)

    def run_all(llm, governor, abort: threading.Event, feed=None) -> None:
        """Run tasks from ``pending`` until it is empty or the watchdog aborts. A task cut short by a safety stop
        is recorded as interrupted and retried once after the restart; a second interruption is final."""
        sched = SlotScheduler(args.parallel, args.ctx_size, governor=governor)
        core = HarnessCore(llm, store, scheduler=sched, solo_config=solo, ultra_settings=ultra)
        try:
            while pending and not abort.is_set():
                task = pending[0]
                n_done = len(summary["results"]) + 1
                print(f"=== [{n_done}/{len(tasks)}] {task['id']} ({task['mode']}) {time.strftime('%H:%M:%S')}", flush=True)
                try:
                    rec = run_task(core, task, out, abort, retry=bool(retried.get(task["id"])),
                                   effort=args.effort or None)
                except Exception as exc:
                    rec = {"id": task["id"], "phase": task["phase"], "mode": task["mode"], "passed": False,
                           "runner_error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]}
                if feed is not None:
                    rec["min_free_pct_so_far"] = feed.min_free
                aborted = abort.is_set()
                if aborted and not retried.get(task["id"]):
                    retried[task["id"]] = True  # interrupted by a safety stop: keep the record, run it again later
                    rec["interrupted_by_safety_stop"] = True
                    (out / "tasks" / f"{task['id']}.interrupted.json").write_text(
                        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
                    summary.setdefault("interrupted", []).append(task["id"])
                    save()
                    break
                pending.pop(0)
                (out / "tasks" / f"{task['id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1),
                                                                    encoding="utf-8")
                summary["results"].append({k: rec.get(k) for k in ("id", "phase", "mode", "passed", "wall_s",
                                                                    "agent_status", "team", "runner_error")}
                                          | {"checks": [(c["type"], c.get("ok")) for c in rec.get("checks", [])],
                                             "format_errors": (rec.get("metrics") or {}).get("format_errors"),
                                             "max_prompt_tokens": (rec.get("metrics") or {}).get("max_prompt_tokens")})
                save()
                print(f"    -> passed={rec.get('passed')} wall={rec.get('wall_s')}s "
                      f"{rec.get('runner_error') or ''}", flush=True)
                if pending and args.cool_s and not args.dry_run_url:
                    time.sleep(args.cool_s)
        finally:
            core.shutdown(60.0)

    retried: Dict[str, bool] = {}
    if args.dry_run_url:
        run_all(DeepConfClient(args.dry_run_url, {}), None, threading.Event())
    else:
        from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator
        from src.backend.watchdog import LiveResourceMonitor, capture_memory_snapshot, standard_watchdog
        summary["preflight_memory"] = capture_memory_snapshot().to_dict()
        summary["server_starts"] = []
        save()
        for attempt in range(args.max_restarts + 1):
            if not pending:
                break
            if attempt:
                print(f"--- safety stop; cooling {args.restart_cool_s}s before restart {attempt}", flush=True)
                time.sleep(args.restart_cool_s)
            start: Dict[str, Any] = {"at": datetime.datetime.now().isoformat(timespec="seconds"),
                                     "free_pct_before": capture_memory_snapshot().free_pct}
            summary["server_starts"].append(start)
            save()
            try:
                with LMStudioCoordinator() as coord:
                    wd = standard_watchdog()
                    t0 = time.monotonic()
                    with ExitStack() as stack:
                        extra_args: List[str] = []
                        if args.cache_ram >= 0:
                            extra_args.extend(["--cache-ram", str(args.cache_ram)])
                        if args.spec_type and args.spec_type != "none":
                            extra_args.extend(["--spec-type", args.spec_type])
                        srv = stack.enter_context(IsolatedLlamaServer(
                            ctx_size=args.ctx_size, parallel=args.parallel, kv_type=args.kv_type,
                            vision_enabled=not args.no_vision, cpu_ple=True, lazy_mode="on", kv_unified=True,
                            ctx_checkpoints=args.checkpoints, log_path=out / f"server_{attempt}.log", watchdog=wd,
                            gpu_lock=coord.gpu_lock,
                            extra_args=(extra_args or None)))
                        start["startup_s"] = round(time.monotonic() - t0, 1)
                        mon = stack.enter_context(LiveResourceMonitor(wd, srv.proc.pid, interval_s=3.0))
                        feed = stack.enter_context(MemoryFeed(mon))
                        llm = DeepConfClient(srv.base_url, srv.headers, mon.abort_event,
                                             vision_enabled=not args.no_vision)
                        try:
                            run_all(llm, MemoryGovernor(feed.sample), mon.abort_event, feed)
                        finally:
                            start["watchdog_abort"] = mon.abort_event.is_set()
                            start["watchdog_error"] = mon.last_error
                            start["min_free_pct"] = feed.min_free
                            start["max_swapout_mib_s"] = feed.max_swapout
                            (out / f"memory_trace_{attempt}.json").write_text(json.dumps(feed.history),
                                                                              encoding="utf-8")
                            save()
            except Exception as exc:  # e.g. the watchdog refusing to start: record and maybe retry
                start["start_error"] = f"{type(exc).__name__}: {exc}"
                save()
        if pending:
            summary["not_run"] = [t["id"] for t in pending]
    summary["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    summary["passed"] = sum(1 for r in summary["results"] if r.get("passed"))
    save()
    print(f"WROTE {out}  passed {summary['passed']}/{len(summary['results'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
