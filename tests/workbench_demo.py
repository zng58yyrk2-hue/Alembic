"""A scripted fake model for showing and testing the workbench without loading the real 35B model.

    python3 -I scripts/workbench.py --demo

Whatever you type, each mode plays one rehearsed run at a human-watchable pace: quick answers with formatted
text, solo writes and tests a module, and Ultra runs a real two-member team (a timer module with unit tests and
a web page) through the real harness - the files, tool runs, checks and host ledger are all genuine; only the
model's words are scripted.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from src.harness.agent_loop import SOLO_SYSTEM
from src.harness.core import QUICK_SYSTEM
from src.harness.orchestrator import MAIN_SYSTEM
from src.harness.web_search import with_web_prompt

PACE = {"delay": 0.8, "chunk_delay": 0.018, "content_delay": 0.012}


def call(tool: str, **args: Any):
    return (tool, json.dumps(args, ensure_ascii=False))


# ---------------------------------------------------------------------------------------------- quick
QUICK_THINKING = ("The user wants a quick overview of the three modes. A comparison table, a short rule for picking one, "
                  "and a tiny example. Keep it brief.")
QUICK_ANSWER = """Here is the difference between the three modes in one table:

| Mode | Good for | Speed | Uses tools? |
|---|---|---|---|
| **Chat** | A question, a rewrite | Fastest | No, it only answers |
| **Work** | One file, one bug fix | Medium | Yes: write → run → read errors → fix |
| **Ultra** | Multi-module builds, multi-scene animations | Slowest, strongest | Yes, plus up to 4 parallel agents |

**How to pick:**
1. If one reply answers it, use Chat.
2. If the code has to actually run, use Work.
3. If it splits into parts that can each be checked, hand it to Ultra.

Example: in Work mode it writes a function and really runs the tests:

```python
def add(a, b):
    return a + b
```

> Tip: the mode is fixed when a chat starts. Start a new chat to switch.
"""

# ---------------------------------------------------------------------------------------------- solo
FIB = '''def fib(n: int) -> int:
    """The n-th Fibonacci number (fib(0) = 0, fib(1) = 1), iteratively."""
    if n < 0:
        raise ValueError("n must be >= 0")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
'''
FIB_TEST = '''import unittest
from fib import fib


class FibTests(unittest.TestCase):
    def test_small(self):
        self.assertEqual([fib(i) for i in range(8)], [0, 1, 1, 2, 3, 5, 8, 13])

    def test_large(self):
        self.assertEqual(fib(90), 2880067194370816120)

    def test_negative(self):
        with self.assertRaises(ValueError):
            fib(-1)
'''
SOLO_STEPS: List[Dict[str, Any]] = [
    {"reasoning": "Plan first: implement, write tests, run them.", "calls": [call("update_todo", items=[
        {"text": "Implement fib.py", "status": "in_progress"}, {"text": "Write unit tests", "status": "pending"},
        {"text": "Run the tests and confirm", "status": "pending"}])]},
    {"reasoning": "Iterative, O(n) time; negative input should raise.", "content": "```python\n" + FIB + "```",
     "calls": [call("write_file", path="fib.py", block=1)]},
    {"reasoning": "Cover small values, a large value and a negative input.", "content": "```python\n" + FIB_TEST + "```",
     "calls": [call("write_file", path="test_fib.py", block=1)]},
    {"reasoning": "Now actually run the tests.", "calls": [call("run_tests", path="test_fib.py")]},
    {"reasoning": "All three tests pass. Update the plan and deliver.", "calls": [call("update_todo", items=[
        {"text": "Implement fib.py", "status": "done"}, {"text": "Write unit tests", "status": "done"},
        {"text": "Run the tests and confirm", "status": "done"}])]},
    {"reasoning": "Write the summary.", "content": "Done. `fib.py` and its tests are in the task folder.\n\n"
     "- **Implementation**: iterative, so even `fib(90)` is instant; negative input raises.\n"
     "- **Verification**: `test_fib.py` has 3 tests, **all passing** (the Checks tab shows the results the host ran itself)."},
]

# ---------------------------------------------------------------------------------------------- ultra
BRIEF = """# Pomodoro: shared contract

## Timer logic `pomodoro.py` (job timer)
- `PHASES = {"focus": 25, "short": 5, "long": 15}` (minutes)
- `next_phase(phase, done_focus)`: after a focus block, every 4th focus goes to `long`, otherwise `short`; a break goes back to `focus`
- `fmt(seconds)` -> `"MM:SS"`

## Page `index.html` (job page)
- One file, no external resources; progress ring + large clock + start/pause button `id="toggle"`, reset button `id="reset"`
- Clock element `id="clock"`; driven by requestAnimationFrame
"""
POMODORO = '''PHASES = {"focus": 25, "short": 5, "long": 15}


def next_phase(phase: str, done_focus: int) -> str:
    """Which phase follows ``phase``; ``done_focus`` counts finished focus blocks including this one."""
    if phase not in PHASES:
        raise ValueError(f"unknown phase {phase!r}")
    if phase == "focus":
        return "long" if done_focus % 4 == 0 else "short"
    return "focus"


def fmt(seconds: int) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"
'''
POMODORO_TEST = '''import unittest
from pomodoro import PHASES, fmt, next_phase


class PomodoroTests(unittest.TestCase):
    def test_cycle(self):
        self.assertEqual([next_phase("focus", n) for n in (1, 2, 3, 4)], ["short", "short", "short", "long"])
        self.assertEqual(next_phase("long", 4), "focus")

    def test_fmt(self):
        self.assertEqual(fmt(25 * 60), "25:00")
        self.assertEqual(fmt(61), "01:01")
        self.assertEqual(fmt(-3), "00:00")

    def test_phases(self):
        self.assertEqual(PHASES["focus"], 25)
'''
PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pomodoro</title>
<style>
  body { margin: 0; min-height: 100vh; display: grid; place-items: center; background: #f4efe4;
         font-family: -apple-system, "PingFang SC", sans-serif; color: #26221c; }
  .card { text-align: center; }
  svg { width: 260px; height: 260px; }
  #clock { font-size: 56px; font-variant-numeric: tabular-nums; letter-spacing: 2px; margin-top: -170px; }
  .label { color: #8a8170; margin: 6px 0 120px; }
  button { font: inherit; border: 1px solid #26221c; background: transparent; border-radius: 999px;
           padding: 8px 22px; margin: 0 6px; cursor: pointer; }
  button.primary { background: #c8462f; border-color: #c8462f; color: #fff; }
</style>
</head>
<body>
<div class="card">
  <svg viewBox="0 0 120 120">
    <circle cx="60" cy="60" r="52" fill="none" stroke="#e3dccd" stroke-width="8"/>
    <circle id="ring" cx="60" cy="60" r="52" fill="none" stroke="#c8462f" stroke-width="8"
            stroke-linecap="round" stroke-dasharray="326.7" stroke-dashoffset="0" transform="rotate(-90 60 60)"/>
  </svg>
  <div id="clock">25:00</div>
  <div class="label" id="phase">Focus</div>
  <button id="toggle" class="primary">Start</button><button id="reset">Reset</button>
</div>
<script>
  const total = 25 * 60;
  let left = total, running = false, last = null;
  const clock = document.getElementById("clock"), ring = document.getElementById("ring");
  const toggle = document.getElementById("toggle");
  const fmt = (s) => String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(Math.floor(s % 60)).padStart(2, "0");
  function draw() {
    clock.textContent = fmt(Math.ceil(left));
    ring.setAttribute("stroke-dashoffset", String(326.7 * (1 - left / total)));
  }
  function tick(now) {
    if (running && last !== null) left = Math.max(0, left - (now - last) / 1000 * 60);
    last = now;
    draw();
    requestAnimationFrame(tick);
  }
  toggle.addEventListener("click", () => { running = !running; toggle.textContent = running ? "Pause" : "Start"; });
  document.getElementById("reset").addEventListener("click", () => { left = total; running = false; toggle.textContent = "Start"; });
  running = true;
  toggle.textContent = "Pause";
  requestAnimationFrame(tick);
</script>
</body>
</html>
"""
MEMBERS = [
    dict(name="timer", goal="Implement pomodoro.py (timer logic) per BRIEF.md and write test_pomodoro.py", effort="high",
         owns=["pomodoro.py", "test_pomodoro.py"], acceptance=[{"tool": "run_tests", "path": "test_pomodoro.py"}]),
    dict(name="page", goal="Build index.html per BRIEF.md: progress ring, large clock, start/pause and reset", effort="high",
         owns=["index.html"], acceptance=[{"tool": "check_web", "path": "index.html"}]),
]
MAIN_STEPS: List[Dict[str, Any]] = [
    {"reasoning": "This splits cleanly: the timer logic and the page are independent and can each be checked. Plan first.",
     "calls": [call("update_todo", items=[
         {"text": "Write the shared contract BRIEF.md", "status": "in_progress"}, {"text": "Dispatch 2 agents: logic + page", "status": "pending"},
         {"text": "Verify the whole thing", "status": "pending"}])]},
    {"reasoning": "Two independent parts: split by module. Check the playbook.", "calls": [call("load_playbook", name="split_modules")]},
    {"reasoning": "Pin down the interface first so both agents share one contract.", "content": "```markdown\n" + BRIEF + "```",
     "calls": [call("write_file", path="BRIEF.md", block=1)]},
    {"reasoning": "Dispatch: timer owns the logic and tests, page owns the web page; each writes only its own files.",
     "calls": [call("spawn_subagents", brief_file="BRIEF.md", tasks=MEMBERS)]},
    {"reasoning": "Both agents delivered and the host re-check passed. Run the tests once more myself.",
     "calls": [call("run_tests", path="test_pomodoro.py")]},
    {"reasoning": "All green. Wrap up.", "calls": [call("update_todo", items=[
        {"text": "Write the shared contract BRIEF.md", "status": "done"}, {"text": "Dispatch 2 agents: logic + page", "status": "done"},
        {"text": "Verify the whole thing", "status": "done"}])]},
    {"reasoning": "Write the hand-off note.", "content": "The Pomodoro page is done, built by **2 agents in parallel**:\n\n"
     "| Job | Delivered | Host check |\n|---|---|---|\n| timer | `pomodoro.py` + 3 tests | ✓ all tests pass |\n"
     "| page | `index.html` ring timer | ✓ page check passes |\n\n"
     "Open `index.html` in the file list to preview it (it runs in an isolated, offline sandbox)."},
]
MEMBER_STEPS = {
    "timer": [
        {"reasoning": "Write the logic per the contract.", "content": "```python\n" + POMODORO + "```",
         "calls": [call("write_file", path="pomodoro.py", block=1)]},
        {"reasoning": "Test the cycle, the formatting and the constants.", "content": "```python\n" + POMODORO_TEST + "```",
         "calls": [call("write_file", path="test_pomodoro.py", block=1)]},
        {"reasoning": "Run the tests.", "calls": [call("run_tests", path="test_pomodoro.py")]},
        {"reasoning": "Passing. Submit.", "calls": [call("submit_report", status="done",
                                                summary="pomodoro.py done, all 3 tests pass")]},
    ],
    "page": [
        {"reasoning": "One-file page: SVG ring + requestAnimationFrame.", "content": "```html\n" + PAGE + "```",
         "calls": [call("write_file", path="index.html", block=1)]},
        {"reasoning": "Check the structure and script errors.", "calls": [call("check_web", path="index.html",
                                                        required_ids=["clock", "toggle", "reset"])]},
        {"reasoning": "Check passed. Submit.", "calls": [call("submit_report", status="done",
                                                  summary="index.html done: progress ring, start/pause, reset; page check passes")]},
    ],
}


def _step(steps: List[Dict[str, Any]], messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    since = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=0)
    done = sum(1 for m in messages[since:] if m.get("role") == "assistant")
    return steps[min(done, len(steps) - 1)]


def respond(body: Dict[str, Any]) -> Dict[str, Any]:
    msgs = body.get("messages") or []
    system = msgs[0].get("content") if msgs else ""
    if system in (QUICK_SYSTEM, with_web_prompt(QUICK_SYSTEM)):
        step = {"reasoning": QUICK_THINKING, "content": QUICK_ANSWER}
    elif system in (MAIN_SYSTEM, with_web_prompt(MAIN_SYSTEM)):
        step = _step(MAIN_STEPS, msgs)
    elif system in (SOLO_SYSTEM, with_web_prompt(SOLO_SYSTEM)):
        step = _step(SOLO_STEPS, msgs)
    else:
        match = re.search(r"YOUR JOB \((\w+)\)", str(msgs[1].get("content") if len(msgs) > 1 else ""))
        steps = MEMBER_STEPS.get(match.group(1) if match else "", [{"content": "OK"}])
        step = _step(steps, msgs)
    return {"reasoning": step.get("reasoning", ""), "content": step.get("content", ""),
            "tool_calls": step.get("calls", []), **PACE}
