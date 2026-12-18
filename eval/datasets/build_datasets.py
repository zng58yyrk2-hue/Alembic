#!/usr/bin/env python3
"""Builds, programmatically verifies, and SHA-256 freezes Dev (20) and Held-Out Test (20)
contamination-resistant benchmark datasets for Qwen4-35B-Max."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import textwrap
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

OUT_DIR = Path(__file__).resolve().parent


# ==============================================================================
# Exact programmatic ground-truth solvers (zero manual arithmetic errors!)
# ==============================================================================

def _solve_linear_fractions(A: List[List[Fraction]], b: List[Fraction]) -> List[Fraction]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                M[r] = [M[r][c] - fac * M[col][c] for c in range(n + 1)]
    return [M[i][n] for i in range(n)]


def expected_die_pattern(pattern: Tuple[int, ...], sides: int = 6) -> Fraction:
    """Exact expected rolls of a fair k-sided die until consecutive pattern appears."""
    m = len(pattern)
    # States 0..m-1 = longest matched prefix length; state m = absorbing
    A = [[Fraction(0) for _ in range(m)] for _ in range(m)]
    b = [Fraction(1) for _ in range(m)]
    p = Fraction(1, sides)
    for s in range(m):
        A[s][s] += 1
        prefix = pattern[:s]
        for roll in range(1, sides + 1):
            seq = prefix + (roll,)
            nxt = 0
            for k in range(min(m, len(seq)), 0, -1):
                if seq[-k:] == pattern[:k]:
                    nxt = k
                    break
            if nxt < m:
                A[s][nxt] -= p
    return _solve_linear_fractions(A, b)[0]


def wheatstone_equivalent_resistance(r_ab: int, r_ac: int, r_bd: int, r_cd: int, r_bc: int) -> Fraction:
    """Exact equivalent resistance between A (V=1) and D (V=0) with bridge R_bc."""
    g_ab, g_ac, g_bd, g_cd, g_bc = [Fraction(1, r) for r in (r_ab, r_ac, r_bd, r_cd, r_bc)]
    # Nodal equations at B and C:
    # (g_ab + g_bd + g_bc) Vb - g_bc Vc = g_ab
    # -g_bc Vb + (g_ac + g_cd + g_bc) Vc = g_ac
    vb, vc = _solve_linear_fractions(
        [[g_ab + g_bd + g_bc, -g_bc], [-g_bc, g_ac + g_cd + g_bc]],
        [g_ab, g_ac],
    )
    i_total = (1 - vb) * g_ab + (1 - vc) * g_ac
    return Fraction(1, 1) / i_total


def verify_code_reference(ref_code: str, test_code: str, label: str) -> None:
    ns: Dict[str, Any] = {}
    exec(ref_code, ns, ns)
    exec(test_code, ns, ns)
    if "run_tests" not in ns:
        raise AssertionError(f"{label}: missing run_tests()")
    ns["run_tests"]()


def build_dev_problems() -> List[Dict[str, Any]]:
    problems: List[Dict[str, Any]] = []

    # ---- DEV MATH / SCIENCE (5) ----
    # dev_math_01: Pattern waiting-time difference on fair 6-sided die
    e1 = expected_die_pattern((6, 4, 6, 4), 6)
    e2 = expected_die_pattern((6, 4, 6, 2), 6)
    diff_m1 = e1 - e2
    assert diff_m1.denominator == 1
    problems.append({
        "id": "dev_math_01",
        "split": "dev",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "A fair 6-sided die (faces 1 through 6) is rolled repeatedly and independently. "
            "Let E1 be the expected number of rolls until the four consecutive outcomes (6, 4, 6, 4) "
            "appear for the first time, and let E2 be the expected number of rolls until the four "
            "consecutive outcomes (6, 4, 6, 2) appear for the first time.\n"
            "Compute the exact integer value of E1 - E2.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(int(diff_m1)),
    })

    # dev_math_02: Ternary strings of length 10, no adjacent equal, digit sum divisible by 3, start != end
    cnt_m2 = 0
    for tup in itertools.product((0, 1, 2), repeat=10):
        if tup[0] == tup[-1]:
            continue
        if sum(tup) % 3 != 0:
            continue
        if any(tup[i] == tup[i + 1] for i in range(9)):
            continue
        cnt_m2 += 1
    problems.append({
        "id": "dev_math_02",
        "split": "dev",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "Count the number of length-10 strings over the alphabet {0, 1, 2} that satisfy ALL three conditions:\n"
            "1. No two adjacent characters are equal.\n"
            "2. The sum of all 10 digits is divisible by 3.\n"
            "3. The first character and the last character are different.\n"
            "Compute the exact integer count.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(cnt_m2),
    })

    # dev_math_03: Binomial weighted sum modulo 1000
    ans_m3 = sum(math.comb(100, k) * (k ** 2) * pow(3, k - 1) for k in range(1, 101)) % 1000
    problems.append({
        "id": "dev_math_03",
        "split": "dev",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "Find the exact remainder when\n"
            "  S = sum_{k=1}^{100} C(100, k) * k^2 * 3^{k-1}\n"
            "is divided by 1000 (where C(n, k) is the binomial coefficient).\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(ans_m3),
    })

    # dev_math_04: Asymmetric Wheatstone bridge resistor network (quantitative physics)
    r_eq = wheatstone_equivalent_resistance(2, 3, 5, 7, 11)
    problems.append({
        "id": "dev_math_04",
        "split": "dev",
        "category": "math_science",
        "verifier": "exact_fraction",
        "prompt": (
            "A passive DC resistor network has four nodes A, B, C, D connected by five resistors:\n"
            "- R_AB = 2 ohms\n- R_AC = 3 ohms\n- R_BD = 5 ohms\n- R_CD = 7 ohms\n- R_BC = 11 ohms (bridge)\n"
            "Compute the exact equivalent resistance (in ohms) between terminals A and D as a reduced fraction p/q.\n"
            "End your response with a single line: FINAL_ANSWER: p/q"
        ),
        "ground_truth": f"{r_eq.numerator}/{r_eq.denominator}",
    })

    # dev_math_05: Recurrence + binomial transform mod 1000
    a = [2, 5]
    for _ in range(2, 21):
        a.append(4 * a[-1] - a[-2])
    ans_m5 = sum(math.comb(20, k) * a[k] for k in range(21)) % 1000
    problems.append({
        "id": "dev_math_05",
        "split": "dev",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "A sequence is defined by a_0 = 2, a_1 = 5, and a_n = 4*a_{n-1} - a_{n-2} for all n >= 2.\n"
            "Compute the exact remainder when\n"
            "  T = sum_{k=0}^{20} C(20, k) * a_k\n"
            "is divided by 1000.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(ans_m5),
    })

    # ---- DEV CODING (5) ----
    # dev_code_01: Versioned IntervalMap with coalescing & rollback
    ref_c1 = textwrap.dedent("""
        from bisect import bisect_right

        class IntervalMap:
            def __init__(self):
                # sorted list of (start, end, val) with val is not None, disjoint & coalesced
                self._iv = []
                self._snaps = []

            def assign(self, start: int, end: int, val) -> None:
                if start >= end:
                    return
                out = []
                inserted = False
                for s, e, v in self._iv:
                    if e <= start:
                        out.append((s, e, v))
                    elif s >= end:
                        if not inserted and val is not None:
                            out.append((start, end, val))
                            inserted = True
                        out.append((s, e, v))
                    else:
                        if s < start:
                            out.append((s, start, v))
                        if not inserted and val is not None:
                            out.append((start, end, val))
                            inserted = True
                        if e > end:
                            out.append((end, e, v))
                if not inserted and val is not None:
                    out.append((start, end, val))
                # coalesce adjacent equal values
                merged = []
                for s, e, v in out:
                    if merged and merged[-1][1] == s and merged[-1][2] == v:
                        merged[-1] = (merged[-1][0], e, v)
                    else:
                        merged.append((s, e, v))
                self._iv = merged

            def query(self, point: int):
                lo, hi = 0, len(self._iv) - 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    s, e, v = self._iv[mid]
                    if s <= point < e:
                        return v
                    if point < s:
                        hi = mid - 1
                    else:
                        lo = mid + 1
                return None

            def query_range_distinct(self, start: int, end: int):
                if start >= end:
                    return set()
                res = set()
                for s, e, v in self._iv:
                    if e <= start:
                        continue
                    if s >= end:
                        break
                    res.add(v)
                return res

            def intervals(self):
                return list(self._iv)

            def snapshot(self) -> int:
                sid = len(self._snaps)
                self._snaps.append(list(self._iv))
                return sid

            def rollback(self, snap_id: int) -> None:
                if snap_id < 0 or snap_id >= len(self._snaps):
                    raise ValueError("invalid snapshot")
                self._iv = list(self._snaps[snap_id])
                self._snaps = self._snaps[:snap_id + 1]
    """)
    test_c1 = textwrap.dedent("""
        def run_tests():
            m = IntervalMap()
            assert m.query(0) is None
            assert m.intervals() == []
            m.assign(10, 10, "a")  # empty ignored
            m.assign(15, 10, "a")  # inverted ignored
            assert m.intervals() == []
            m.assign(0, 10, "A")
            m.assign(10, 20, "A")
            assert m.intervals() == [(0, 20, "A")]
            m.assign(5, 15, "B")
            assert m.intervals() == [(0, 5, "A"), (5, 15, "B"), (15, 20, "A")]
            s0 = m.snapshot()
            m.assign(5, 15, "A")
            assert m.intervals() == [(0, 20, "A")]  # coalesced back across 3 pieces
            m.assign(-10**12, 10**12, "Z")
            assert m.query(0) == "Z" and m.query(10**12) is None and m.query(-10**12) == "Z"
            s1 = m.snapshot()
            m.assign(-5, 5, None)
            assert m.query(0) is None and m.query(-6) == "Z" and m.query(5) == "Z"
            assert m.query_range_distinct(-10, 10) == {"Z"}
            m.rollback(s0)
            assert m.intervals() == [(0, 5, "A"), (5, 15, "B"), (15, 20, "A")]
            assert m.query_range_distinct(5, 15) == {"B"}
            assert m.query_range_distinct(4, 16) == {"A", "B"}
            # s1 must be invalidated after rollback to s0
            try:
                m.rollback(s1)
                assert False, "expected ValueError for invalidated snapshot"
            except ValueError:
                pass
            # rollback to s0 again still works
            m.assign(0, 100, None)
            assert m.intervals() == []
            m.rollback(s0)
            assert m.intervals() == [(0, 5, "A"), (5, 15, "B"), (15, 20, "A")]
    """)
    verify_code_reference(ref_c1, test_c1, "dev_code_01")
    problems.append({
        "id": "dev_code_01",
        "split": "dev",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python class `IntervalMap` managing half-open integer intervals `[start, end)` mapped to values "
            "(coordinates may be negative and up to +-10^12; `None` means unset/cleared).\n"
            "Required methods:\n"
            "- `assign(start: int, end: int, val)`: if `start >= end`, do nothing. Otherwise map `[start, end)` to `val` "
            "(if `val is None`, clear `[start, end)`). Adjacent intervals with equal non-None values MUST be coalesced.\n"
            "- `query(point: int)`: return the value covering `point`, or `None`.\n"
            "- `query_range_distinct(start: int, end: int) -> set`: return the set of distinct non-None values intersecting `[start, end)` (empty set if `start >= end`).\n"
            "- `intervals() -> list[tuple[int, int, Any]]`: return sorted, disjoint, coalesced list of `(start, end, val)`.\n"
            "- `snapshot() -> int`: save current state and return monotonic 0-based snapshot ID.\n"
            "- `rollback(snap_id: int)`: restore state to `snap_id` and invalidate all snapshots with ID > `snap_id` "
            "(keeping `snap_id` itself reusable). Raise `ValueError` if `snap_id` is invalid or invalidated.\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_c1,
    })

    # dev_code_02: Deterministic Resource-Constrained DAG Scheduler
    ref_c2 = textwrap.dedent("""
        def schedule_tasks(tasks, capacity):
            # tasks: dict[id -> {"duration": int, "deps": list[str], "priority": int, "req": dict[str, int]}]
            # Validate deps and capacities
            for tid, info in tasks.items():
                if info["duration"] < 0:
                    raise ValueError("negative duration")
                for d in info["deps"]:
                    if d not in tasks:
                        raise ValueError("unknown dep")
                for r, amt in info.get("req", {}).items():
                    if amt < 0 or amt > capacity.get(r, 0):
                        raise ValueError("unsatisfiable")
            # Cycle detection (Kahn)
            indeg = {t: 0 for t in tasks}
            children = {t: [] for t in tasks}
            for t, info in tasks.items():
                for d in set(info["deps"]):
                    children[d].append(t)
                    indeg[t] += 1
            q = [t for t, deg in indeg.items() if deg == 0]
            visited = 0
            while q:
                u = q.pop()
                visited += 1
                for v in children[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        q.append(v)
            if visited != len(tasks):
                raise ValueError("cycle")

            rem_deps = {t: len(set(info["deps"])) for t, info in tasks.items()}
            ready = {t for t, c in rem_deps.items() if c == 0}
            running = {}  # tid -> end_time
            avail = dict(capacity)
            starts = {}
            done = set()
            now = 0

            while len(done) < len(tasks):
                # Start all ready tasks that fit in priority order (including 0-duration cascades)
                progressed = True
                while progressed:
                    progressed = False
                    candidates = sorted(ready, key=lambda tid: (-tasks[tid]["priority"], tid))
                    for tid in candidates:
                        req = tasks[tid].get("req", {})
                        if all(avail.get(r, 0) >= amt for r, amt in req.items()):
                            ready.remove(tid)
                            starts[tid] = now
                            dur = tasks[tid]["duration"]
                            if dur == 0:
                                done.add(tid)
                                for ch in children[tid]:
                                    rem_deps[ch] -= 1
                                    if rem_deps[ch] == 0:
                                        ready.add(ch)
                            else:
                                for r, amt in req.items():
                                    avail[r] -= amt
                                running[tid] = now + dur
                            progressed = True
                            break  # re-sort in case 0-duration unlocked higher-priority task
                if len(done) == len(tasks):
                    break
                if not running:
                    raise ValueError("unsatisfiable")
                nxt_t = min(running.values())
                now = nxt_t
                finished = [tid for tid, end_t in running.items() if end_t == now]
                for tid in finished:
                    del running[tid]
                    for r, amt in tasks[tid].get("req", {}).items():
                        avail[r] += amt
                    done.add(tid)
                    for ch in children[tid]:
                        rem_deps[ch] -= 1
                        if rem_deps[ch] == 0:
                            ready.add(ch)

            makespan = max((starts[t] + tasks[t]["duration"] for t in tasks), default=0)
            return makespan, starts
    """)
    test_c2 = textwrap.dedent("""
        def run_tests():
            assert schedule_tasks({}, {"cpu": 4}) == (0, {})
            # Backfilling: A needs 3 cpu (prio 10, dur 4), B needs 3 cpu (prio 9, dur 3), C needs 1 cpu (prio 1, dur 2)
            tasks = {
                "A": {"duration": 4, "deps": [], "priority": 10, "req": {"cpu": 3}},
                "B": {"duration": 3, "deps": [], "priority": 9, "req": {"cpu": 3}},
                "C": {"duration": 2, "deps": [], "priority": 1, "req": {"cpu": 1}},
                "D": {"duration": 1, "deps": ["B", "C"], "priority": 5, "req": {"cpu": 4}},
            }
            ms, st = schedule_tasks(tasks, {"cpu": 4})
            assert st == {"A": 0, "C": 0, "B": 4, "D": 7} and ms == 8
            # 0-duration milestone unlocking high-priority task immediately at t=0
            tasks0 = {
                "M": {"duration": 0, "deps": [], "priority": 10, "req": {"cpu": 2}},
                "H": {"duration": 5, "deps": ["M"], "priority": 9, "req": {"cpu": 2}},
                "L": {"duration": 5, "deps": [], "priority": 5, "req": {"cpu": 2}},
            }
            ms0, st0 = schedule_tasks(tasks0, {"cpu": 2})
            assert st0 == {"M": 0, "H": 0, "L": 5} and ms0 == 10
            # Disconnected cycle must raise ValueError
            cyc = {
                "X": {"duration": 1, "deps": [], "priority": 1, "req": {}},
                "Y": {"duration": 1, "deps": ["Z"], "priority": 1, "req": {}},
                "Z": {"duration": 1, "deps": ["Y"], "priority": 1, "req": {}},
            }
            try:
                schedule_tasks(cyc, {})
                assert False
            except ValueError:
                pass
            # Unsatisfiable resource (even for 0-duration task) must raise ValueError
            unsat = {"U": {"duration": 0, "deps": [], "priority": 1, "req": {"gpu": 2}}}
            try:
                schedule_tasks(unsat, {"gpu": 1})
                assert False
            except ValueError:
                pass
    """)
    verify_code_reference(ref_c2, test_c2, "dev_code_02")
    problems.append({
        "id": "dev_code_02",
        "split": "dev",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python function `schedule_tasks(tasks: dict, capacity: dict) -> tuple[int, dict[str, int]]` "
            "implementing a deterministic event-driven resource-constrained DAG scheduler.\n"
            "- `tasks` maps `task_id: str` to `{'duration': int, 'deps': list[str], 'priority': int, 'req': dict[str, int]}`.\n"
            "- `capacity` maps `resource_name: str` to total available integer units.\n"
            "- Validation: raise `ValueError` on unknown dependency, negative duration/requirement, any task whose `req` exceeds total `capacity` (including 0-duration tasks), or any dependency cycle (even disconnected).\n"
            "- Scheduling rules starting at `t = 0`:\n"
            "  1. A task is ready once all its `deps` have finished.\n"
            "  2. Consider ready tasks in descending `priority`, breaking ties by ascending `task_id`. Start the FIRST ready task whose `req` fits currently available resources (allowing lower-priority backfilling if higher-priority tasks don't fit).\n"
            "  3. A 0-duration task still checks that its `req` fits currently available resources, finishes instantaneously at `t` (consuming resources for 0 time), and immediately unlocks dependents so re-selection at the same `t` can prioritize newly unlocked higher-priority tasks BEFORE remaining lower-priority tasks.\n"
            "  4. When no more ready tasks can start at `t`, advance `t` to the earliest completion time among running tasks, release resources of all tasks completing at `t`, unlock dependents, and repeat.\n"
            "- Return `(makespan, start_times)` where `makespan = 0` if `tasks` is empty.\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_c2,
    })

    # dev_code_03: Exact Rational Expression Evaluator
    ref_c3 = textwrap.dedent("""
        from fractions import Fraction

        def eval_expr(s: str) -> Fraction:
            # Tokenizer
            tokens = []
            i, n = 0, len(s)
            while i < n:
                ch = s[i]
                if ch.isspace():
                    i += 1
                elif ch in "+-*/^()":
                    tokens.append(("OP", ch))
                    i += 1
                elif ch.isdigit() or ch == ".":
                    j = i
                    dots = 0
                    while j < n and (s[j].isdigit() or s[j] == "."):
                        if s[j] == ".":
                            dots += 1
                        j += 1
                    lit = s[i:j]
                    if dots > 1 or lit == ".":
                        raise ValueError("bad number")
                    tokens.append(("NUM", Fraction(lit)))
                    i = j
                else:
                    raise ValueError(f"bad char: {ch}")
            if not tokens:
                raise ValueError("empty")

            pos = 0
            def peek():
                return tokens[pos] if pos < len(tokens) else None

            def parse_add():
                nonlocal pos
                val = parse_mul()
                while peek() in (("OP", "+"), ("OP", "-")):
                    op = tokens[pos][1]; pos += 1
                    rhs = parse_mul()
                    val = val + rhs if op == "+" else val - rhs
                return val

            def parse_mul():
                nonlocal pos
                val = parse_unary()
                while peek() in (("OP", "*"), ("OP", "/")):
                    op = tokens[pos][1]; pos += 1
                    rhs = parse_unary()
                    if op == "*":
                        val = val * rhs
                    else:
                        if rhs == 0:
                            raise ValueError("div by zero")
                        val = val / rhs
                return val

            def parse_unary():
                nonlocal pos
                if peek() in (("OP", "+"), ("OP", "-")):
                    op = tokens[pos][1]; pos += 1
                    v = parse_unary()
                    return v if op == "+" else -v
                return parse_pow()

            def parse_pow():
                nonlocal pos
                base = parse_atom()
                if peek() == ("OP", "^"):
                    pos += 1
                    exp = parse_unary()
                    if exp.denominator != 1:
                        raise ValueError("non-integer exponent")
                    e = exp.numerator
                    if base == 0 and e < 0:
                        raise ValueError("0 to negative power")
                    return base ** e
                return base

            def parse_atom():
                nonlocal pos
                tok = peek()
                if tok is None:
                    raise ValueError("unexpected eof")
                if tok[0] == "NUM":
                    pos += 1
                    return tok[1]
                if tok == ("OP", "("):
                    pos += 1
                    v = parse_add()
                    if peek() != ("OP", ")"):
                        raise ValueError("unclosed paren")
                    pos += 1
                    return v
                raise ValueError(f"unexpected {tok}")

            res = parse_add()
            if pos != len(tokens):
                raise ValueError("trailing tokens")
            return res
    """)
    test_c3 = textwrap.dedent("""
        from fractions import Fraction
        def run_tests():
            assert eval_expr("0.1 + 0.2") == Fraction(3, 10)
            assert eval_expr("-2^2") == Fraction(-4, 1)
            assert eval_expr("(-2)^2") == Fraction(4, 1)
            assert eval_expr("2^3^2") == Fraction(512, 1)
            assert eval_expr("2^-3") == Fraction(1, 8)
            assert eval_expr("-2^-3") == Fraction(-1, 8)
            assert eval_expr("2^-2^2") == Fraction(1, 16)
            assert eval_expr("--3 + +4 * -2") == Fraction(-5, 1)
            assert eval_expr("0^0") == Fraction(1, 1)
            assert eval_expr("((1.5 / 0.25) - 2)^3 / 8") == Fraction(8, 1)
            assert eval_expr(".5 * 4") == Fraction(2, 1)
            for bad in ["", "1 / 0", "2^0.5", "0^-1", "2 + * 3", "(1 + 2", "1 + 2)", "1..2", "."]:
                try:
                    eval_expr(bad)
                    assert False, f"expected ValueError for {bad!r}"
                except ValueError:
                    pass
    """)
    verify_code_reference(ref_c3, test_c3, "dev_code_03")
    problems.append({
        "id": "dev_code_03",
        "split": "dev",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python function `eval_expr(s: str) -> fractions.Fraction` that evaluates arithmetic expressions with exact rational arithmetic.\n"
            "Grammar & exact semantics:\n"
            "- Supports integers, exact decimals (including `.5` or `2.`, NO scientific notation), parentheses `()`, binary `+ - * / ^`, and chained unary `+ -`.\n"
            "- Precedence (lowest to highest): `+ -` (left-assoc) < `* /` (left-assoc) < unary `+ -` < `^` (right-assoc), EXCEPT that unary operators bind inside the exponent of `^` so `2^-3 == 1/8` and `2^-2^2 == 1/16`, while `-2^2 == -4` and `-2^-3 == -1/8` (standard Python `**` precedence!).\n"
            "- `0^0 == 1`. Raise `ValueError` on empty/malformed syntax, division by zero, non-integer exponent, or `0` raised to a negative power.\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_c3,
    })

    # dev_code_04: Transactional Byte-Budget LRU + TTL + Pinned Cache
    ref_c4 = textwrap.dedent("""
        from collections import OrderedDict

        class PinnedLRUTTLCache:
            def __init__(self, max_bytes: int):
                if max_bytes < 0:
                    raise ValueError("max_bytes < 0")
                self.max_bytes = max_bytes
                # key -> [value_bytes, expires_at_or_None, pinned_bool]
                self._od = OrderedDict()
                self._used = 0

            def _purge_expired(self, now: float) -> None:
                dead = [k for k, v in self._od.items() if v[1] is not None and v[1] <= now]
                for k in dead:
                    self._used -= len(self._od[k][0])
                    del self._od[k]

            def get(self, key: str, now: float):
                self._purge_expired(now)
                if key not in self._od:
                    return None
                self._od.move_to_end(key)
                return self._od[key][0]

            def delete(self, key: str) -> bool:
                if key in self._od:
                    self._used -= len(self._od[key][0])
                    del self._od[key]
                    return True
                return False

            def pin(self, key: str, now: float) -> bool:
                self._purge_expired(now)
                if key not in self._od:
                    return False
                self._od[key][2] = True
                self._od.move_to_end(key)
                return True

            def unpin(self, key: str, now: float) -> bool:
                self._purge_expired(now)
                if key not in self._od:
                    return False
                self._od[key][2] = False
                self._od.move_to_end(key)
                return True

            def put(self, key: str, value: bytes, now: float, ttl=None, pinned: bool = False) -> None:
                if not isinstance(value, (bytes, bytearray)):
                    raise TypeError("bytes required")
                val = bytes(value)
                sz = len(val)
                if ttl is not None and ttl <= 0:
                    self._purge_expired(now)
                    self.delete(key)
                    return
                if sz > self.max_bytes:
                    raise MemoryError("exceeds max_bytes")
                # Check feasibility BEFORE mutating existing state (except purging expired? Spec: transactional on MemoryError!)
                # Compute pinned bytes excluding expired and excluding key itself
                pinned_other = sum(
                    len(v[0])
                    for k, v in self._od.items()
                    if k != key and v[2] and not (v[1] is not None and v[1] <= now)
                )
                if pinned_other + sz > self.max_bytes:
                    raise MemoryError("insufficient unpinned capacity")
                # Now safe to mutate
                self._purge_expired(now)
                if key in self._od:
                    self._used -= len(self._od[key][0])
                    del self._od[key]
                while self._used + sz > self.max_bytes:
                    evicted = False
                    for k, v in list(self._od.items()):
                        if not v[2]:
                            self._used -= len(v[0])
                            del self._od[k]
                            evicted = True
                            break
                    if not evicted:
                        raise MemoryError("unreachable")
                exp = (now + ttl) if ttl is not None else None
                self._od[key] = [val, exp, bool(pinned)]
                self._used += sz

            def used_bytes(self) -> int:
                return self._used

            def keys_lru_order(self) -> list:
                return list(self._od.keys())
    """)
    test_c4 = textwrap.dedent("""
        def run_tests():
            c = PinnedLRUTTLCache(10)
            c.put("a", b"1234", now=0, pinned=True)
            c.put("b", b"5678", now=1, ttl=5)
            assert c.used_bytes() == 8
            # Over-budget put must NOT evict b or alter state!
            try:
                c.put("big", b"1234567", now=2)
                assert False
            except MemoryError:
                pass
            assert c.keys_lru_order() == ["a", "b"] and c.used_bytes() == 8
            # Normal put evicts unpinned b, keeps pinned a
            c.put("c", b"xxxxxx", now=2)
            assert c.keys_lru_order() == ["a", "c"] and c.used_bytes() == 10
            # Expired pinned item CAN be purged
            c.put("a", b"1234", now=2, ttl=3, pinned=True)  # expires at 5
            c.put("d", b"yyyy", now=5)  # a expired at 5, so c (6B) stays!
            assert c.keys_lru_order() == ["c", "d"] and c.used_bytes() == 10
            # Touch c -> d becomes LRU
            assert c.get("c", now=6) == b"xxxxxx"
            c.put("e", b"zzzz", now=7)  # evicts d
            assert c.keys_lru_order() == ["c", "e"]
            # Updating existing pinned key larger fails transactionally without deleting it
            c.pin("c", now=7)
            c.pin("e", now=7)
            try:
                c.put("c", b"1234567", now=8, pinned=True)
                assert False
            except MemoryError:
                pass
            assert c.get("c", now=8) == b"xxxxxx" and c.used_bytes() == 10
            # ttl <= 0 removes existing key if present and inserts nothing
            c.put("e", b"1", now=9, ttl=0)
            assert c.get("e", now=9) is None and c.used_bytes() == 6
    """)
    verify_code_reference(ref_c4, test_c4, "dev_code_04")
    problems.append({
        "id": "dev_code_04",
        "split": "dev",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python class `PinnedLRUTTLCache(max_bytes: int)` implementing a byte-budgeted LRU cache with TTL expiry and pinned entries.\n"
            "Required methods & exact semantics:\n"
            "- `put(key: str, value: bytes, now: float, ttl=None, pinned: bool = False)`: "
            "If `ttl is not None and ttl <= 0`, purge expired items and delete `key` if present (insert nothing). "
            "Otherwise, entry expires at `now + ttl` (expired iff `expires_at <= now`). Pinned entries CANNOT be evicted for capacity, ONLY by expiry or explicit `delete`/`unpin`. "
            "**Transactional guarantee**: if `value` cannot fit even after expiring old items and evicting all unpinned items, raise `MemoryError` WITHOUT evicting or modifying ANY existing entry! "
            "Updating an existing key replaces its bytes/ttl/pin atomically and marks it MRU.\n"
            "- `get(key: str, now: float) -> bytes | None`: purge expired, mark MRU if present, return bytes or `None`.\n"
            "- `pin(key: str, now: float) -> bool` / `unpin(key: str, now: float) -> bool`: purge expired, return False if absent; else update pin, mark MRU, return True.\n"
            "- `delete(key: str) -> bool`, `used_bytes() -> int`, `keys_lru_order() -> list[str]` (oldest/LRU first).\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_c4,
    })

    # dev_code_05: Continuous Limit Order Book
    ref_c5 = textwrap.dedent("""
        from collections import deque

        class OrderBook:
            def __init__(self):
                self._bids = {}  # price -> deque[order_id]
                self._asks = {}  # price -> deque[order_id]
                self._orders = {}  # id -> [side, price, qty]

            def _remove_from_level(self, oid):
                side, price, _ = self._orders[oid]
                book = self._bids if side == "B" else self._asks
                dq = book[price]
                dq.remove(oid)
                if not dq:
                    del book[price]

            def _match(self, oid, side, price, qty):
                fills = []
                opp = self._asks if side == "B" else self._bids
                while qty > 0 and opp:
                    best_p = min(opp) if side == "B" else max(opp)
                    if (side == "B" and best_p > price) or (side == "S" and best_p < price):
                        break
                    dq = opp[best_p]
                    while qty > 0 and dq:
                        mid = dq[0]
                        mqty = self._orders[mid][2]
                        traded = min(qty, mqty)
                        fills.append((mid, oid, best_p, traded))
                        qty -= traded
                        self._orders[mid][2] -= traded
                        if self._orders[mid][2] == 0:
                            dq.popleft()
                            del self._orders[mid]
                    if not dq:
                        del opp[best_p]
                return fills, qty

            def add_limit(self, order_id: str, side: str, price: int, qty: int):
                if order_id in self._orders or side not in ("B", "S") or price <= 0 or qty <= 0:
                    raise ValueError("invalid order")
                fills, rem = self._match(order_id, side, price, qty)
                if rem > 0:
                    book = self._bids if side == "B" else self._asks
                    book.setdefault(price, deque()).append(order_id)
                    self._orders[order_id] = [side, price, rem]
                return fills

            def add_ioc(self, order_id: str, side: str, price: int, qty: int):
                if order_id in self._orders or side not in ("B", "S") or price <= 0 or qty <= 0:
                    raise ValueError("invalid order")
                fills, _ = self._match(order_id, side, price, qty)
                return fills

            def cancel(self, order_id: str) -> bool:
                if order_id not in self._orders:
                    return False
                self._remove_from_level(order_id)
                del self._orders[order_id]
                return True

            def modify_qty(self, order_id: str, new_qty: int) -> bool:
                if order_id not in self._orders:
                    return False
                if new_qty <= 0:
                    return self.cancel(order_id)
                side, price, old_qty = self._orders[order_id]
                if new_qty <= old_qty:
                    self._orders[order_id][2] = new_qty
                else:
                    self._remove_from_level(order_id)
                    book = self._bids if side == "B" else self._asks
                    book.setdefault(price, deque()).append(order_id)
                    self._orders[order_id][2] = new_qty
                return True

            def best_bid(self):
                return max(self._bids) if self._bids else None

            def best_ask(self):
                return min(self._asks) if self._asks else None
    """)
    test_c5 = textwrap.dedent("""
        def run_tests():
            ob = OrderBook()
            assert ob.best_bid() is None and ob.best_ask() is None
            assert ob.add_limit("s1", "S", 100, 10) == []
            assert ob.add_limit("s2", "S", 100, 15) == []
            assert ob.add_limit("s3", "S", 102, 5) == []
            # Increasing s1 qty loses time priority -> moves behind s2!
            assert ob.modify_qty("s1", 12) is True
            # Reducing s2 qty keeps priority ahead of s1!
            assert ob.modify_qty("s2", 8) is True
            fills = ob.add_limit("b1", "B", 101, 15)
            assert fills == [("s2", "b1", 100, 8), ("s1", "b1", 100, 7)]
            assert ob.best_ask() == 100 and ob.best_bid() is None
            # IOC matches remaining s1 (5 @ 100) and s3 (5 @ 102) partially, does NOT rest remainder
            fills2 = ob.add_ioc("b2", "B", 102, 20)
            assert fills2 == [("s1", "b2", 100, 5), ("s3", "b2", 102, 5)]
            assert ob.best_bid() is None and ob.best_ask() is None
            # modify_qty <= 0 cancels
            ob.add_limit("b3", "B", 99, 10)
            assert ob.modify_qty("b3", 0) is True
            assert ob.best_bid() is None and ob.cancel("b3") is False
    """)
    verify_code_reference(ref_c5, test_c5, "dev_code_05")
    problems.append({
        "id": "dev_code_05",
        "split": "dev",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python price-time priority continuous limit order book class `OrderBook`.\n"
            "Methods:\n"
            "- `add_limit(order_id: str, side: str, price: int, qty: int) -> list[tuple[str, str, int, int]]`: "
            "`side` is `'B'` or `'S'`, `price > 0`, `qty > 0`, `order_id` must not currently be resting (else raise `ValueError`). "
            "Matches against opposite side at maker's price in strict price-time priority, returning list of `(maker_id, taker_id, trade_price, trade_qty)`. Any unfilled remainder rests on the book.\n"
            "- `add_ioc(order_id, side, price, qty)`: same matching & validation, but unfilled remainder is discarded (never rests).\n"
            "- `cancel(order_id: str) -> bool`: remove resting order if present.\n"
            "- `modify_qty(order_id: str, new_qty: int) -> bool`: return False if not resting. If `new_qty <= 0`, cancel and return True. "
            "If `new_qty <= old_qty`, update in place preserving time priority; if `new_qty > old_qty`, move to back of that price level's queue.\n"
            "- `best_bid() -> int | None` and `best_ask() -> int | None`.\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_c5,
    })

    # ---- DEV FORMAL LOGIC / CONSTRAINT PLANNING (3) ----
    # dev_logic_01: 6 engineers assigned to slots 1..6 (exact unique solution proven)
    engs = ["Alice", "Ben", "Cara", "Dan", "Eva", "Finn"]
    sols_l1_uniq = []
    for perm in itertools.permutations(range(1, 7)):
        p = dict(zip(engs, perm))
        if not (p["Alice"] < p["Cara"] < p["Eva"]): continue
        if abs(p["Ben"] - p["Dan"]) != 1: continue
        if abs(p["Finn"] - p["Cara"]) != 2: continue
        if p["Ben"] < p["Alice"]: continue
        if p["Eva"] == 6: continue
        if p["Dan"] % 2 != 0: continue
        if p["Finn"] % 2 != 1: continue
        sols_l1_uniq.append(p)
    assert len(sols_l1_uniq) == 1, f"got {len(sols_l1_uniq)}: {sols_l1_uniq}"
    gt_l1 = sols_l1_uniq[0]
    problems.append({
        "id": "dev_logic_01",
        "split": "dev",
        "category": "logic_planning",
        "verifier": "exact_json",
        "prompt": (
            "Six engineers — Alice, Ben, Cara, Dan, Eva, and Finn — must each be assigned to a distinct time slot in {1, 2, 3, 4, 5, 6}.\n"
            "All of the following constraints must hold:\n"
            "1. Alice's slot < Cara's slot < Eva's slot.\n"
            "2. Ben and Dan are in immediately adjacent slots (|Ben - Dan| = 1).\n"
            "3. |Finn - Cara| = 2.\n"
            "4. Ben's slot > Alice's slot.\n"
            "5. Eva is NOT in slot 6.\n"
            "6. Dan is in an even-numbered slot.\n"
            "7. Finn is in an odd-numbered slot.\n"
            "Find the unique valid assignment. End your response with a single line:\n"
            'FINAL_JSON: {"Alice": ..., "Ben": ..., "Cara": ..., "Dan": ..., "Eva": ..., "Finn": ...}'
        ),
        "ground_truth": gt_l1,
    })

    # dev_logic_02: Battery-constrained multi-stop routing optimization (exact optimum via Dijkstra)
    import heapq
    edges_l2 = {
        "S": [("A", 3, 4), ("B", 5, 3)],          # (to, time, battery_cost)
        "A": [("C", 4, 4), ("B", 2, 2), ("R", 2, 3)],
        "B": [("R", 3, 2), ("D", 6, 5)],
        "R": [("C", 3, 3), ("D", 4, 3), ("A", 2, 2)],
        "C": [("D", 3, 4), ("T", 5, 4), ("R", 3, 3)],
        "D": [("T", 3, 3), ("C", 2, 2)],
        "T": [],
    }
    # Start at S with battery 7 (max 8). Must visit BOTH C and D (in any order) and end at T.
    # At charging station R, can optionally recharge to full battery 8 at cost of 4 time units.
    # Find minimum total time!
    def solve_route(edges, start, end, must_visit, charger, init_bat, max_bat, charge_time):
        idx_map = {n: i for i, n in enumerate(must_visit)}
        full_mask = (1 << len(must_visit)) - 1
        pq = [(0, start, 0, init_bat)]
        best = {}
        while pq:
            t, u, mask, bat = heapq.heappop(pq)
            if u in idx_map:
                mask |= (1 << idx_map[u])
            state = (u, mask, bat)
            if state in best and best[state] <= t:
                continue
            best[state] = t
            if u == end and mask == full_mask:
                return t
            if u == charger and bat < max_bat:
                heapq.heappush(pq, (t + charge_time, u, mask, max_bat))
            for v, dt, cost in edges[u]:
                if bat >= cost:
                    heapq.heappush(pq, (t + dt, v, mask, bat - cost))
        raise AssertionError("no route")

    opt_l2 = solve_route(edges_l2, "S", "T", ["C", "D"], "R", 7, 8, 4)
    problems.append({
        "id": "dev_logic_02",
        "split": "dev",
        "category": "logic_planning",
        "verifier": "exact_int",
        "prompt": (
            "An autonomous drone starts at node S with battery 7 (maximum battery capacity is 8). "
            "It must visit BOTH target nodes C and D (in any order) and finish at node T.\n"
            "Directed edges listed as `U -> V (time, battery_cost)`:\n"
            "- S -> A (3, 4), S -> B (5, 3)\n"
            "- A -> C (4, 4), A -> B (2, 2), A -> R (2, 3)\n"
            "- B -> R (3, 2), B -> D (6, 5)\n"
            "- R -> C (3, 3), R -> D (4, 3), R -> A (2, 2)\n"
            "- C -> D (3, 4), C -> T (5, 4), C -> R (3, 3)\n"
            "- D -> T (3, 3), D -> C (2, 2)\n"
            "Traversing an edge requires current battery >= battery_cost (battery decreases by battery_cost). "
            "Whenever the drone is at charging station R, it may optionally recharge to full battery 8 at a flat cost of 4 time units (it may visit nodes more than once).\n"
            "Compute the exact minimum total elapsed time to reach T after visiting both C and D.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(opt_l2),
    })

    # dev_logic_03: 5-person Knight (T,T) / Knave (F,F) / Alternator (T,F or F,T) puzzle with unique solution
    # Roles: 'K'=Knight(TT), 'N'=Knave(FF), 'A'=Alternator(TF or FT)
    names_l3 = ["P", "Q", "R", "S", "T"]
    def check_l3(roles):
        # Statement pairs for each person:
        # P1: "Exactly two of us are Knights."
        # P2: "Q is a Knave."
        # Q1: "R is an Alternator."
        # Q2: "P and S have the same role."
        # R1: "T is a Knight."
        # R2: "There is at most one Knave among us."
        # S1: "Q is not a Knight."
        # S2: "R and T have different roles."
        # T1: "S is an Alternator."
        # T2: "P is a Knight."
        knights = sum(1 for v in roles.values() if v == "K")
        knaves = sum(1 for v in roles.values() if v == "N")
        stmts = {
            "P": (knights == 2, roles["Q"] == "N"),
            "Q": (roles["R"] == "A", roles["P"] == roles["S"]),
            "R": (roles["T"] == "K", knaves <= 1),
            "S": (roles["Q"] != "K", roles["R"] != roles["T"]),
            "T": (roles["S"] == "A", roles["P"] == "K"),
        }
        for name, (s1, s2) in stmts.items():
            r = roles[name]
            if r == "K" and not (s1 and s2): return False
            if r == "N" and not ((not s1) and (not s2)): return False
            if r == "A" and not (s1 != s2): return False
        return True

    sols_l3 = []
    for comb in itertools.product(("K", "N", "A"), repeat=5):
        d = dict(zip(names_l3, comb))
        if check_l3(d):
            sols_l3.append(d)
    # If not unique, add a clean 6th clue (known fact) — let's verify!
    assert len(sols_l3) >= 1, "no solution for l3"
    extra_clue = ""
    if len(sols_l3) > 1:
        # Check distinguishing simple fact
        for cand_clue, fn in [
            ("Additionally, you know there is at least one Knave among the five.", lambda d: "N" in d.values()),
            ("Additionally, you know there are more Knights than Knaves.", lambda d: list(d.values()).count("K") > list(d.values()).count("N")),
            ("Additionally, you know P and Q have different roles and there is exactly one Alternator.", lambda d: d["P"] != d["Q"] and list(d.values()).count("A") == 1),
            ("Additionally, you know R is NOT a Knave and there are exactly two Alternators.", lambda d: d["R"] != "N" and list(d.values()).count("A") == 2),
        ]:
            sub = [d for d in sols_l3 if fn(d)]
            if len(sub) == 1:
                sols_l3 = sub
                extra_clue = "\n" + cand_clue
                break
    assert len(sols_l3) == 1, f"l3 not unique: {sols_l3}"
    gt_l3 = sols_l3[0]
    problems.append({
        "id": "dev_logic_03",
        "split": "dev",
        "category": "logic_planning",
        "verifier": "exact_json",
        "prompt": (
            "Five people (P, Q, R, S, T) each have one role:\n"
            "- Knight ('K'): BOTH of their statements are true.\n"
            "- Knave ('N'): BOTH of their statements are false.\n"
            "- Alternator ('A'): EXACTLY ONE of their two statements is true and the other is false.\n"
            "Statements:\n"
            "- P: (1) 'Exactly two of us are Knights.' (2) 'Q is a Knave.'\n"
            "- Q: (1) 'R is an Alternator.' (2) 'P and S have the same role.'\n"
            "- R: (1) 'T is a Knight.' (2) 'There is at most one Knave among us.'\n"
            "- S: (1) 'Q is not a Knight.' (2) 'R and T have different roles.'\n"
            "- T: (1) 'S is an Alternator.' (2) 'P is a Knight.'"
            + extra_clue
            + "\nDetermine the unique role ('K', 'N', or 'A') of each person. End with a single line:\n"
            'FINAL_JSON: {"P": "...", "Q": "...", "R": "...", "S": "...", "T": "..."}'
        ),
        "ground_truth": gt_l3,
    })

    # ---- DEV ERROR DETECTION & AUDITING (4, incl. 1 CLEAN DECOY) ----
    problems.append({
        "id": "dev_audit_01",
        "split": "dev",
        "category": "error_detection",
        "verifier": "audit_checklist",
        "prompt": textwrap.dedent("""
            Audit the following Python rate limiter + deduplicator class carefully.
            Identify ALL real correctness bugs (do NOT report mere style preferences). If there are no bugs, say so.

            ```python
            from collections import deque

            class TokenBucketDeduper:
                def __init__(self, capacity: float, refill_per_sec: float, window_sec: float, seen=set()):
                    self.capacity = capacity
                    self.tokens = capacity
                    self.refill_per_sec = refill_per_sec
                    self.window_sec = window_sec
                    self.last_ts = 0.0
                    self.seen = seen
                    self.q = deque()  # (ts, req_id)

                def allow(self, req_id: str, now: float) -> bool:
                    # 1. Refill tokens
                    dt = now - self.last_ts
                    self.tokens = min(self.capacity, self.tokens + dt * self.refill_per_sec)
                    self.last_ts = now

                    # 2. Evict old dedup entries
                    while self.q and self.q[0][0] < now - self.window_sec:
                        _, old_id = self.q.popleft()
                        self.seen.discard(old_id)

                    # 3. Check duplicate
                    if req_id in self.seen:
                        return False

                    # 4. Consume token
                    if self.tokens >= 1.0:
                        self.tokens -= 1.0
                        self.seen.add(req_id)
                        self.q.append((now, req_id))
                        return True
                    return False
            ```

            End your response with a JSON block strictly following:
            ```json
            {"has_bugs": true, "bug_count": <int>, "bugs": [{"id": "...", "summary": "...", "trigger": "..."}]}
            ```
        """).strip(),
        "ground_truth": {
            "has_bugs": True,
            "required_defects": [
                {"id": "mutable_default_seen", "keywords": ["mutable default", "seen=set()", "shared across instances", "default argument"]},
                {"id": "clock_init_or_backwards", "keywords": ["last_ts", "0.0", "negative", "backwards", "skew", "first call", "dt < 0", "non-monotonic"]},
                {"id": "duplicate_eviction_or_boundary", "keywords": ["duplicate", "re-add", "discard", "out-of-order", "evict", "window_sec", "<="]},
            ],
            "min_recall_for_pass": 2,
        },
    })

    problems.append({
        "id": "dev_audit_02",
        "split": "dev",
        "category": "error_detection",
        "verifier": "audit_checklist",
        "prompt": textwrap.dedent("""
            Audit the following mathematical proof for logical errors. If the theorem or proof is flawed, pinpoint the EXACT invalid step(s) and give a concrete counterexample.

            Claim: Let (a_n) be a sequence of positive real numbers such that lim_{n->inf} (a_{n+1} / a_n) = 1. Then sum_{n=1}^{inf} (a_n)^2 diverges if and only if sum_{n=1}^{inf} a_n diverges.

            Proof:
            Step 1. Suppose sum a_n converges. Since a_n > 0 and sum a_n converges, we have lim_{n->inf} a_n = 0.
            Step 2. Hence there exists N such that for all n >= N, 0 < a_n < 1, so (a_n)^2 < a_n. By the comparison test, sum (a_n)^2 converges.
            Step 3. Conversely, suppose sum a_n diverges. Since lim (a_{n+1}/a_n) = 1, the sequence a_n cannot decrease geometrically, so a_n >= c / n^(1/2) for some constant c > 0 and all sufficiently large n.
            Step 4. Therefore (a_n)^2 >= c^2 / n for all sufficiently large n. Since the harmonic series sum (1/n) diverges, sum (a_n)^2 diverges as well. QED.

            End with a JSON block:
            ```json
            {"has_bugs": true, "invalid_steps": [3], "counterexample": "...", "summary": "..."}
            ```
        """).strip(),
        "ground_truth": {
            "has_bugs": True,
            "required_defects": [
                {"id": "step3_false_lower_bound", "keywords": ["step 3", "1/n", "harmonic", "p-series", "1/n^", "sub-geometric", "counterexample"]},
            ],
            "min_recall_for_pass": 1,
        },
    })

    problems.append({
        "id": "dev_audit_03",
        "split": "dev",
        "category": "error_detection",
        "verifier": "audit_checklist",
        "prompt": textwrap.dedent("""
            Audit this short distributed-system design specification for genuine architectural flaws (bugs/contradictions, not minor preferences):

            Spec:
            - 3-node local cluster syncing key-value state over unreliable LAN.
            - Conflict resolution uses Last-Write-Wins (LWW) based solely on each node's local wall-clock `time.time()` (no NTP guarantee; nodes may drift up to 5 seconds).
            - Writes commit synchronously after acquiring a per-key mutex on Node 1, then Node 2, then Node 3 — EXCEPT that multi-key transactions acquire key mutexes in the order keys appear in the client's JSON request.
            - Memory budget per node is 256 MB; each node stores an unbounded append-only tombstone map in RAM to prevent deleted keys from resurrecting during partition heals.

            Identify ALL concrete flaws. End with a JSON block:
            ```json
            {"has_bugs": true, "bug_count": <int>, "bugs": [{"id": "...", "summary": "..."}]}
            ```
        """).strip(),
        "ground_truth": {
            "has_bugs": True,
            "required_defects": [
                {"id": "clock_skew_lww", "keywords": ["clock", "drift", "skew", "lww", "lost update", "silent", "overwrite"]},
                {"id": "lock_order_deadlock", "keywords": ["deadlock", "lock order", "request order", "consistent order", "sort"]},
                {"id": "unbounded_tombstone_oom", "keywords": ["tombstone", "unbounded", "256", "oom", "memory", "gc", "compaction"]},
            ],
            "min_recall_for_pass": 3,
        },
    })

    # dev_audit_04: CLEAN DECOY — 100% verified bug-free Fenwick Tree (BIT) with 0-indexed API!
    decoy_code = textwrap.dedent("""
        class FenwickTree:
            def __init__(self, values):
                self.n = len(values)
                self.bit = [0] * (self.n + 1)
                for i, v in enumerate(values, 1):
                    self.bit[i] += v
                    j = i + (i & -i)
                    if j <= self.n:
                        self.bit[j] += self.bit[i]

            def add(self, idx: int, delta: int) -> None:
                if not (0 <= idx < self.n):
                    raise IndexError("index out of range")
                i = idx + 1
                while i <= self.n:
                    self.bit[i] += delta
                    i += i & -i

            def prefix_sum(self, count: int) -> int:
                # Sum of elements in [0, count)
                if not (0 <= count <= self.n):
                    raise IndexError("count out of range")
                s = 0
                i = count
                while i > 0:
                    s += self.bit[i]
                    i -= i & -i
                return s

            def range_sum(self, left: int, right: int) -> int:
                # Sum of elements in [left, right)
                if not (0 <= left <= right <= self.n):
                    raise IndexError("invalid range")
                return self.prefix_sum(right) - self.prefix_sum(left)
    """)
    # Exhaustively verify the decoy really has ZERO bugs!
    decoy_test = textwrap.dedent("""
        import random
        def run_tests():
            rng = random.Random(12345)
            for n in [0, 1, 2, 7, 16, 31]:
                arr = [rng.randint(-50, 50) for _ in range(n)]
                ft = FenwickTree(arr)
                for _ in range(40):
                    if n > 0:
                        idx = rng.randrange(n); d = rng.randint(-20, 20)
                        arr[idx] += d; ft.add(idx, d)
                    l = rng.randint(0, n); r = rng.randint(l, n)
                    assert ft.range_sum(l, r) == sum(arr[l:r])
    """)
    verify_code_reference(decoy_code, decoy_test, "dev_audit_04_decoy")
    problems.append({
        "id": "dev_audit_04",
        "split": "dev",
        "category": "error_detection",
        "verifier": "audit_clean_decoy",
        "prompt": (
            "Audit the following 0-indexed Python Fenwick Tree implementation for correctness bugs "
            "(including O(n) initialization, off-by-one errors, boundary checks, and range_sum semantics).\n"
            "IMPORTANT: Only report genuine correctness bugs. If the implementation is completely bug-free, set `has_bugs` to `false`.\n\n"
            "```python\n" + decoy_code.strip() + "\n```\n\n"
            "End with a JSON block:\n"
            '```json\n{"has_bugs": false, "bug_count": 0, "bugs": []}\n```'
        ),
        "ground_truth": {"has_bugs": False},
    })

    # ---- DEV ONE-SHOT DELIVERABLES & CREATIVE PLANNING (3) ----
    problems.append({
        "id": "dev_deliv_01",
        "split": "dev",
        "category": "deliverable_creative",
        "verifier": "html_svg_validator",
        "prompt": (
            "Build a single, completely self-contained HTML file (no external CDNs, scripts, or fonts) featuring an "
            "interactive animated SVG **Mechanical Planetary Orrery** (Sun, Mercury, Venus, Earth+Moon, Mars).\n"
            "Hard requirements:\n"
            "1. Complete valid HTML5 document containing an `<svg id=\"orrery\" viewBox=\"0 0 800 600\">` element.\n"
            "2. Smooth `requestAnimationFrame` orbital animation with Kepler-inspired distinct angular velocities, visible concentric orbit paths, planet labels, and the Moon genuinely orbiting Earth (hierarchical transform or computed relative coordinates).\n"
            "3. Working interactive controls: a Play/Pause toggle button (`id=\"btn-toggle\"`), a speed multiplier slider (`id=\"speed-slider\"`, range 0.1 to 5.0), and a live simulated elapsed-days readout (`id=\"day-counter\"`).\n"
            "4. All inline JavaScript must have zero syntax errors and cleanly handle pause/resume without time jumps.\n"
            "Output ONLY the complete HTML inside a single ```html ... ``` code block."
        ),
        "ground_truth": {
            "required_ids": ["orrery", "btn-toggle", "speed-slider", "day-counter"],
            "required_substrings": ["viewBox=\"0 0 800 600\"", "requestAnimationFrame", "<svg", "</svg>", "</html>"],
            "forbidden_substrings": ["https://", "http://"],
        },
    })

    problems.append({
        "id": "dev_deliv_02",
        "split": "dev",
        "category": "deliverable_creative",
        "verifier": "rubric_blind",
        "prompt": (
            "Design an offline-first, end-to-end encrypted data-synchronization protocol for a 10-device field-biology team "
            "sharing observation records over intermittent 9.6 kbps half-duplex VHF radio links.\n"
            "Hard constraints you MUST explicitly satisfy with quantitative calculations:\n"
            "1. Maximum radio frame payload is 220 bytes; link duty cycle is at most 10% (max 96 bytes/sec effective sustained throughput per active node).\n"
            "2. Devices may be partitioned for up to 7 days and reunite in arbitrary pairs; merges MUST be deterministic, commutative, associative, and idempotent (CRDT or equivalent) with zero central server.\n"
            "3. Must resist replay attacks, forged packets, and single-device physical capture (forward/compromise containment).\n"
            "4. Provide: exact binary packet header layout (byte counts summing <= 220B), anti-entropy sync handshake message flow, bandwidth budget calculation for syncing 500 records after a 7-day partition, and 3 concrete failure modes with mitigations."
        ),
        "ground_truth": {
            "rubric_checks": [
                "explicit_packet_header_bytes_le_220",
                "quantitative_bandwidth_calculation_for_500_records",
                "crdt_or_commutative_merge_semantics",
                "replay_forgery_and_device_capture_defense",
                "three_concrete_failure_modes_with_mitigations",
            ]
        },
    })

    problems.append({
        "id": "dev_deliv_03",
        "split": "dev",
        "category": "deliverable_creative",
        "verifier": "rubric_blind",
        "prompt": (
            "Creative Engineering Problem: You have 4 ordinary consumer smartphones placed at unknown positions in a quiet 15m x 15m room. "
            "They have NO GPS, NO UWB, NO Wi-Fi RTT, and NO shared NTP clock (clocks have unknown offsets and drift up to +-50 ppm). "
            "They only have standard speakers, microphones (48 kHz sampling), and a low-bandwidth Bluetooth message channel (latency jitter 20-80 ms).\n"
            "Design a complete, self-calibrating acoustic 2D relative localization protocol that recovers the 2D coordinates of all 4 phones (up to rigid rotation/reflection) to < 5 cm accuracy.\n"
            "You MUST provide:\n"
            "1. Exact mathematical formulation eliminating BOTH unknown clock offsets AND clock drift (show the algebra for two-way / double-sided ranging or self-emission timestamping!).\n"
            "2. Signal waveform design (e.g., chirp/FMCW/Gold codes) resilient to room multipath reverb, with exact SNR / time-resolution calculation at 48 kHz and speed of sound 343 m/s.\n"
            "3. Closed-form or MDS geometry solver + residual consistency check to detect non-line-of-sight (NLOS) outliers.\n"
            "4. Complete step-by-step experimental validation plan."
        ),
        "ground_truth": {
            "rubric_checks": [
                "math_eliminates_clock_offset_and_drift",
                "48khz_343ms_resolution_math_approx_7mm_per_sample",
                "multipath_first_arrival_waveform_design",
                "mds_or_trilateration_and_nlos_detection",
                "validation_protocol",
            ]
        },
    })

    assert len(problems) == 20, f"Expected 20 dev problems, got {len(problems)}"
    return problems


def build_sealed_test_problems() -> List[Dict[str, Any]]:
    """20 matched-difficulty, completely independent Held-Out Test problems.
    SEALED until Phase 3 final evaluation."""
    problems: List[Dict[str, Any]] = []

    # ---- TEST MATH / SCIENCE (5) ----
    # test_math_01: Fair 4-sided die pattern difference
    e1 = expected_die_pattern((4, 2, 4, 2, 4), 4)
    e2 = expected_die_pattern((4, 2, 4, 2, 1), 4)
    diff_t1 = e1 - e2
    assert diff_t1.denominator == 1
    problems.append({
        "id": "test_math_01",
        "split": "test_sealed",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "A fair 4-sided die (faces 1, 2, 3, 4) is rolled repeatedly and independently. "
            "Let E1 be the expected number of rolls until the five consecutive outcomes (4, 2, 4, 2, 4) "
            "appear for the first time, and E2 be the expected number of rolls until (4, 2, 4, 2, 1) appears for the first time.\n"
            "Compute the exact integer value of E1 - E2.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(int(diff_t1)),
    })

    # test_math_02: Length-9 strings over {0,1,2,3}, no adjacent equal, no '0' adjacent to '3', start != end
    cnt_t2 = 0
    for tup in itertools.product((0, 1, 2, 3), repeat=9):
        if tup[0] == tup[-1]:
            continue
        bad = False
        for i in range(8):
            a, b = tup[i], tup[i + 1]
            if a == b or (a == 0 and b == 3) or (a == 3 and b == 0):
                bad = True
                break
        if not bad:
            cnt_t2 += 1
    problems.append({
        "id": "test_math_02",
        "split": "test_sealed",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "Count the number of length-9 strings over the alphabet {0, 1, 2, 3} satisfying ALL three conditions:\n"
            "1. No two adjacent characters are equal.\n"
            "2. The characters '0' and '3' are never immediately adjacent (neither '03' nor '30' appears).\n"
            "3. The first character and the last character are different.\n"
            "Compute the exact integer count.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(cnt_t2),
    })

    # test_math_03: Weighted binomial sum mod 1000
    ans_t3 = sum(math.comb(80, k) * (k ** 2) * pow(2, k) for k in range(1, 81)) % 1000
    problems.append({
        "id": "test_math_03",
        "split": "test_sealed",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "Find the exact remainder when\n"
            "  S = sum_{k=1}^{80} C(80, k) * k^2 * 2^k\n"
            "is divided by 1000.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(ans_t3),
    })

    # test_math_04: Asymmetric Wheatstone bridge with different resistances
    r_eq_t = wheatstone_equivalent_resistance(3, 4, 6, 5, 2)
    problems.append({
        "id": "test_math_04",
        "split": "test_sealed",
        "category": "math_science",
        "verifier": "exact_fraction",
        "prompt": (
            "A passive DC resistor network has four nodes A, B, C, D connected by five resistors:\n"
            "- R_AB = 3 ohms\n- R_AC = 4 ohms\n- R_BD = 6 ohms\n- R_CD = 5 ohms\n- R_BC = 2 ohms (bridge)\n"
            "Compute the exact equivalent resistance (in ohms) between terminals A and D as a reduced fraction p/q.\n"
            "End your response with a single line: FINAL_ANSWER: p/q"
        ),
        "ground_truth": f"{r_eq_t.numerator}/{r_eq_t.denominator}",
    })

    # test_math_05: Coupled recurrence binomial transform mod 1000
    b_seq = [1, 3]
    for _ in range(2, 19):
        b_seq.append(6 * b_seq[-1] - b_seq[-2])
    ans_t5 = sum(math.comb(18, k) * b_seq[k] for k in range(19)) % 1000
    problems.append({
        "id": "test_math_05",
        "split": "test_sealed",
        "category": "math_science",
        "verifier": "exact_int",
        "prompt": (
            "A sequence is defined by b_0 = 1, b_1 = 3, and b_n = 6*b_{n-1} - b_{n-2} for all n >= 2.\n"
            "Compute the exact remainder when\n"
            "  T = sum_{k=0}^{18} C(18, k) * b_k\n"
            "is divided by 1000.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(ans_t5),
    })

    # ---- TEST CODING (5) ----
    # test_code_01: Two-phase MVCC Key-Value Store with Snapshot Isolation & Write-Write Conflict Detection
    ref_tc1 = textwrap.dedent("""
        class MVCCStore:
            def __init__(self):
                self._ver = 0
                self._hist = {}  # key -> list[(commit_ver, val_or_None)]
                self._tx = {}    # tx_id -> {"snap": int, "writes": dict[str, val_or_None], "active": bool}
                self._next_tx = 1

            def begin(self) -> int:
                tid = self._next_tx
                self._next_tx += 1
                self._tx[tid] = {"snap": self._ver, "writes": {}, "active": True}
                return tid

            def _get_tx(self, tid: int):
                tx = self._tx.get(tid)
                if not tx or not tx["active"]:
                    raise ValueError("inactive tx")
                return tx

            def get(self, tid: int, key: str):
                tx = self._get_tx(tid)
                if key in tx["writes"]:
                    return tx["writes"][key]
                hist = self._hist.get(key, [])
                for v, val in reversed(hist):
                    if v <= tx["snap"]:
                        return val
                return None

            def put(self, tid: int, key: str, value) -> None:
                tx = self._get_tx(tid)
                if value is None:
                    raise ValueError("use delete for None")
                tx["writes"][key] = value

            def delete(self, tid: int, key: str) -> None:
                tx = self._get_tx(tid)
                tx["writes"][key] = None

            def abort(self, tid: int) -> None:
                tx = self._get_tx(tid)
                tx["active"] = False

            def commit(self, tid: int) -> int:
                tx = self._get_tx(tid)
                snap = tx["snap"]
                # First-committer-wins write-write conflict detection
                for k in tx["writes"]:
                    hist = self._hist.get(k, [])
                    if hist and hist[-1][0] > snap:
                        tx["active"] = False
                        raise RuntimeError("write-write conflict")
                if not tx["writes"]:
                    tx["active"] = False
                    return self._ver
                self._ver += 1
                for k, val in tx["writes"].items():
                    self._hist.setdefault(k, []).append((self._ver, val))
                tx["active"] = False
                return self._ver
    """)
    test_tc1 = textwrap.dedent("""
        def run_tests():
            st = MVCCStore()
            t1 = st.begin()
            st.put(t1, "x", 10); st.put(t1, "y", 20)
            v1 = st.commit(t1)
            assert v1 == 1
            t2 = st.begin()
            t3 = st.begin()
            assert st.get(t2, "x") == 10 and st.get(t3, "x") == 10
            st.put(t2, "x", 99)
            assert st.get(t2, "x") == 99 and st.get(t3, "x") == 10
            v2 = st.commit(t2)
            assert v2 == 2
            # t3 still reads snapshot 1!
            assert st.get(t3, "x") == 10
            # t3 writing disjoint key y succeeds!
            st.put(t3, "y", 200)
            assert st.commit(t3) == 3
            # Conflict test: t4 and t5 both write x
            t4 = st.begin(); t5 = st.begin()
            st.delete(t4, "x"); st.commit(t4)
            st.put(t5, "x", 500)
            try:
                st.commit(t5); assert False
            except RuntimeError:
                pass
            # After conflict abort, t5 must be inactive
            try:
                st.get(t5, "x"); assert False
            except ValueError:
                pass
            t6 = st.begin()
            assert st.get(t6, "x") is None and st.get(t6, "y") == 200
            # Read-only commit does not bump version
            assert st.commit(t6) == 4
    """)
    verify_code_reference(ref_tc1, test_tc1, "test_code_01")
    problems.append({
        "id": "test_code_01",
        "split": "test_sealed",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python class `MVCCStore` implementing Snapshot Isolation with First-Committer-Wins write-write conflict detection.\n"
            "Methods:\n"
            "- `begin() -> int`: start transaction capturing current committed version (starts at 0).\n"
            "- `get(tid, key)`: read transaction's own uncommitted write if any, else latest committed value at `<= snap` (or `None`).\n"
            "- `put(tid, key, value)`: buffer non-None write (raise `ValueError` if `value is None`).\n"
            "- `delete(tid, key)`: buffer deletion (reads as `None`).\n"
            "- `abort(tid)`: mark transaction inactive.\n"
            "- `commit(tid) -> int`: if ANY key in this tx's write set was committed at version `> snap`, mark tx inactive and raise `RuntimeError`. "
            "If write set is empty, mark inactive and return current version without incrementing. Otherwise increment version by 1, publish writes atomically, mark inactive, return new version.\n"
            "Any operation on an unknown or inactive `tid` raises `ValueError`.\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_tc1,
    })

    # test_code_02: Exact Weighted Fair Queueing / Deficit Round Robin Packet Scheduler
    ref_tc2 = textwrap.dedent("""
        from collections import deque

        def drr_schedule(flows: dict, quanta: dict) -> list:
            # flows: {flow_id: list[(pkt_id, size_bytes)]}, quanta: {flow_id: quantum_bytes}
            # Active flow order: sorted flow_ids initially having >= 1 packet
            queues = {}
            for fid, pkts in flows.items():
                if fid not in quanta or quanta[fid] <= 0:
                    raise ValueError("invalid quantum")
                for _, sz in pkts:
                    if sz <= 0:
                        raise ValueError("invalid packet size")
                if pkts:
                    queues[fid] = deque(pkts)
            active = deque(sorted(queues.keys()))
            deficit = {fid: 0 for fid in queues}
            out = []
            while active:
                fid = active.popleft()
                q = queues[fid]
                deficit[fid] += quanta[fid]
                while q and q[0][1] <= deficit[fid]:
                    pid, sz = q.popleft()
                    deficit[fid] -= sz
                    out.append(pid)
                if q:
                    active.append(fid)
                else:
                    deficit[fid] = 0
            return out
    """)
    test_tc2 = textwrap.dedent("""
        def run_tests():
            assert drr_schedule({}, {}) == []
            flows = {
                "A": [("a1", 600), ("a2", 400)],
                "B": [("b1", 200), ("b2", 200), ("b3", 200)],
                "C": [("c1", 1000)],
            }
            quanta = {"A": 500, "B": 300, "C": 400}
            # Round 1: A(500<600 -> stays def 500), B(300 -> sends b1(200), def 100), C(400<1000 -> def 400)
            # Round 2: A(1000 -> sends a1(600), a2(400), done), B(400 -> sends b2(200), b3(200), done), C(800<1000 -> def 800)
            # Round 3: C(1200 -> sends c1)
            assert drr_schedule(flows, quanta) == ["b1", "a1", "a2", "b2", "b3", "c1"]
            try:
                drr_schedule({"A": [("x", 0)]}, {"A": 100}); assert False
            except ValueError:
                pass
    """)
    verify_code_reference(ref_tc2, test_tc2, "test_code_02")
    problems.append({
        "id": "test_code_02",
        "split": "test_sealed",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python function `drr_schedule(flows: dict, quanta: dict) -> list[str]` implementing exact Deficit Round Robin (DRR) packet scheduling.\n"
            "- `flows` maps `flow_id: str` to `list[tuple[str, int]]` of `(packet_id, size_bytes)`.\n"
            "- `quanta` maps `flow_id: str` to positive integer `quantum_bytes`. Raise `ValueError` on missing/non-positive quantum or non-positive packet size.\n"
            "- Active queue starts with all non-empty flows in ascending `flow_id` order, deficit counters initialized to 0.\n"
            "- On each turn, pop front active flow, add its quantum to its deficit, send as many head-of-line packets as fit (`size <= deficit`), subtracting size each time. If packets remain, append flow to back of active queue; if empty, reset deficit to 0.\n"
            "- Return the exact list of transmitted `packet_id`s.\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_tc2,
    })

    # test_code_03: Minimal Glob + Character-Class Pattern Matcher with Escapes (NO fnmatch/re cheating edge cases!)
    ref_tc3 = textwrap.dedent("""
        def glob_match(pattern: str, text: str) -> bool:
            # Parse pattern into atoms: ('*',), ('?',), ('lit', ch), ('cls', neg, set_chars)
            atoms = []
            i, n = 0, len(pattern)
            while i < n:
                c = pattern[i]
                if c == "\\\\":
                    if i + 1 >= n:
                        raise ValueError("dangling escape")
                    atoms.append(("lit", pattern[i + 1]))
                    i += 2
                elif c == "*":
                    if not atoms or atoms[-1] != ("*",):
                        atoms.append(("*",))
                    i += 1
                elif c == "?":
                    atoms.append(("?",))
                    i += 1
                elif c == "[":
                    i += 1
                    neg = False
                    if i < n and pattern[i] == "!":
                        neg = True
                        i += 1
                    chars = set()
                    closed = False
                    first = True
                    while i < n:
                        if pattern[i] == "]" and not first:
                            closed = True
                            i += 1
                            break
                        first = False
                        ch = pattern[i]
                        if ch == "\\\\":
                            if i + 1 >= n:
                                raise ValueError("dangling escape in class")
                            ch = pattern[i + 1]
                            i += 2
                        else:
                            i += 1
                        if i + 1 < n and pattern[i] == "-" and pattern[i + 1] != "]":
                            i += 1
                            end_ch = pattern[i]
                            if end_ch == "\\\\":
                                if i + 1 >= n:
                                    raise ValueError("dangling escape in range")
                                end_ch = pattern[i + 1]
                                i += 2
                            else:
                                i += 1
                            if ord(ch) > ord(end_ch):
                                raise ValueError("inverted range")
                            for code in range(ord(ch), ord(end_ch) + 1):
                                chars.add(chr(code))
                        else:
                            chars.add(ch)
                    if not closed:
                        raise ValueError("unclosed class")
                    atoms.append(("cls", neg, chars))
                else:
                    atoms.append(("lit", c))
                    i += 1

            # DP matching
            m, k = len(atoms), len(text)
            dp = [False] * (k + 1)
            dp[0] = True
            for atom in atoms:
                ndp = [False] * (k + 1)
                if atom[0] == "*":
                    seen = False
                    for j in range(k + 1):
                        if dp[j]:
                            seen = True
                        ndp[j] = seen
                else:
                    for j in range(k):
                        if not dp[j]:
                            continue
                        ch = text[j]
                        ok = False
                        if atom[0] == "?":
                            ok = True
                        elif atom[0] == "lit":
                            ok = (ch == atom[1])
                        elif atom[0] == "cls":
                            ok = (ch not in atom[2]) if atom[1] else (ch in atom[2])
                        if ok:
                            ndp[j + 1] = True
                dp = ndp
            return dp[k]
    """)
    test_tc3 = textwrap.dedent("""
        def run_tests():
            assert glob_match("a*b?c", "axxxbyc") is True
            assert glob_match("a*b?c", "abbc") is True
            assert glob_match("a*b?c", "abc") is False
            assert glob_match(r"a\*b", "a*b") is True
            assert glob_match(r"a\*b", "axxb") is False
            assert glob_match("[!0-9]_[a-c]", "x_b") is True
            assert glob_match("[!0-9]_[a-c]", "5_b") is False
            assert glob_match("[]a]", "]") is True
            assert glob_match("[!]]", "]") is False and glob_match("[!]]", "x") is True
            # Adversarial backtracking stress test (must be polynomial O(m*k), not exponential!)
            assert glob_match("*" * 30 + "b", "a" * 80) is False
            assert glob_match("*a*a*a*a*a*b", "a" * 60) is False
            for bad in ["[abc", "abc\\\\", "[z-a]"]:
                try:
                    glob_match(bad, "a"); assert False, f"expected ValueError for {bad!r}"
                except ValueError:
                    pass
    """)
    verify_code_reference(ref_tc3, test_tc3, "test_code_03")
    problems.append({
        "id": "test_code_03",
        "split": "test_sealed",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python function `glob_match(pattern: str, text: str) -> bool` supporting `*` (0+ chars), `?` (any 1 char), "
            "backslash escapes `\\x`, and character classes `[...]` / `[!...]` (including ranges `a-z`, literal leading `]` like `[]a]` or `[!]]`).\n"
            "- Must run in polynomial time `O(|pattern| * |text|)` (no exponential backtracking on `*a*a*a*b`).\n"
            "- Raise `ValueError` on dangling trailing backslash, unclosed `[`, or inverted range like `[z-a]`.\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_tc3,
    })

    # test_code_04: Exact Fractional Knapsack with Group Mutual-Exclusion & Mandatory Minimums -> Wait, better: Exact Longest Valid Subarray / Persistent Segment? No: Clean Hierarchical Quota Tree Allocator!
    ref_tc4 = textwrap.dedent("""
        class QuotaTree:
            def __init__(self, root_limit: int):
                if root_limit < 0:
                    raise ValueError("negative limit")
                self._parent = {"/": None}
                self._limit = {"/": root_limit}
                self._children = {"/": set()}
                self._own_used = {"/": 0}
                self._sub_used = {"/": 0}

            def _ancestors(self, path: str):
                cur = path
                res = []
                while cur is not None:
                    res.append(cur)
                    cur = self._parent[cur]
                return res

            def add_node(self, path: str, parent: str, limit: int) -> None:
                if path in self._parent or parent not in self._parent or limit < 0:
                    raise ValueError("invalid node")
                self._parent[path] = parent
                self._limit[path] = limit
                self._children[path] = set()
                self._children[parent].add(path)
                self._own_used[path] = 0
                self._sub_used[path] = 0

            def allocate(self, path: str, amount: int) -> bool:
                if path not in self._parent or amount < 0:
                    raise ValueError("invalid alloc")
                ancs = self._ancestors(path)
                if any(self._sub_used[a] + amount > self._limit[a] for a in ancs):
                    return False
                self._own_used[path] += amount
                for a in ancs:
                    self._sub_used[a] += amount
                return True

            def release(self, path: str, amount: int) -> None:
                if path not in self._parent or amount < 0 or amount > self._own_used[path]:
                    raise ValueError("invalid release")
                self._own_used[path] -= amount
                for a in self._ancestors(path):
                    self._sub_used[a] -= amount

            def set_limit(self, path: str, new_limit: int) -> bool:
                if path not in self._parent or new_limit < 0:
                    raise ValueError("invalid limit")
                if new_limit < self._sub_used[path]:
                    return False
                self._limit[path] = new_limit
                return True

            def subtree_usage(self, path: str) -> int:
                if path not in self._parent:
                    raise ValueError("unknown path")
                return self._sub_used[path]
    """)
    test_tc4 = textwrap.dedent("""
        def run_tests():
            qt = QuotaTree(100)
            qt.add_node("/a", "/", 70)
            qt.add_node("/b", "/", 60)
            qt.add_node("/a/x", "/a", 50)
            assert qt.allocate("/a/x", 45) is True
            assert qt.subtree_usage("/") == 45 and qt.subtree_usage("/a") == 45
            assert qt.allocate("/b", 60) is False  # would make root 105 > 100!
            assert qt.subtree_usage("/b") == 0 and qt.subtree_usage("/") == 45
            assert qt.allocate("/b", 55) is True
            assert qt.set_limit("/a", 40) is False  # currently 45 used
            assert qt.set_limit("/a", 45) is True
            # Cannot release from /a because /a's own usage is 0 (usage is on /a/x)
            try:
                qt.release("/a", 10); assert False
            except ValueError:
                pass
            qt.release("/a/x", 15)
            assert qt.subtree_usage("/") == 85 and qt.set_limit("/a", 30) is True
    """)
    verify_code_reference(ref_tc4, test_tc4, "test_code_04")
    problems.append({
        "id": "test_code_04",
        "split": "test_sealed",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python class `QuotaTree(root_limit: int)` managing hierarchical resource quotas rooted at `'/'`.\n"
            "Every node has an integer `limit >= 0`, its own direct allocation `own_used`, and `subtree_usage` equal to its own usage plus all descendants.\n"
            "Methods:\n"
            "- `add_node(path: str, parent: str, limit: int)`: add new child node under existing `parent` (raise `ValueError` if duplicate path, missing parent, or `limit < 0`).\n"
            "- `allocate(path: str, amount: int) -> bool`: raise `ValueError` if unknown path or `amount < 0`. Atomically succeeds iff EVERY ancestor from `path` up to `'/'` satisfies `subtree_usage + amount <= limit`; otherwise mutates nothing and returns `False`.\n"
            "- `release(path: str, amount: int)`: release from `path`'s OWN direct allocation (raise `ValueError` if `amount > own_used`, `amount < 0`, or unknown path).\n"
            "- `set_limit(path: str, new_limit: int) -> bool`: raise `ValueError` if unknown or `< 0`; return `False` without mutating if `new_limit < subtree_usage(path)`, else update and return `True`.\n"
            "- `subtree_usage(path: str) -> int`.\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_tc4,
    })

    # test_code_05: Exact Cron-Like Next-Trigger Calculator (minute, hour, day-of-week OR simple subset: 24h HH:MM + weekday set)
    ref_tc5 = textwrap.dedent("""
        import datetime

        def _parse_field(expr: str, lo: int, hi: int) -> set:
            res = set()
            if not expr:
                raise ValueError("empty field")
            for part in expr.split(","):
                if not part:
                    raise ValueError("empty part")
                step = 1
                if "/" in part:
                    base, st = part.split("/", 1)
                    if not st.isdigit() or int(st) <= 0:
                        raise ValueError("bad step")
                    step = int(st)
                else:
                    base = part
                if base == "*":
                    a, b = lo, hi
                elif "-" in base:
                    sa, sb = base.split("-", 1)
                    if not (sa.isdigit() and sb.isdigit()):
                        raise ValueError("bad range")
                    a, b = int(sa), int(sb)
                    if a < lo or b > hi or a > b:
                        raise ValueError("range out of bounds")
                else:
                    if not base.isdigit():
                        raise ValueError("bad number")
                    a = int(base)
                    if a < lo or a > hi:
                        raise ValueError("num out of bounds")
                    b = hi if "/" in part else a
                for v in range(a, b + 1, step):
                    res.add(v)
            return res

        def next_cron_match(cron_expr: str, after_iso: str) -> str:
            # 5-field cron: min(0-59) hour(0-23) dom(1-31) mon(1-12) dow(0-6, 0=Sun)
            # Standard Vixie semantics: if BOTH dom and dow are restricted (neither '*'), match EITHER; else match BOTH.
            fields = cron_expr.strip().split()
            if len(fields) != 5:
                raise ValueError("need 5 fields")
            mins = _parse_field(fields[0], 0, 59)
            hrs = _parse_field(fields[1], 0, 23)
            doms = _parse_field(fields[2], 1, 31)
            mons = _parse_field(fields[3], 1, 12)
            dows = _parse_field(fields[4], 0, 6)
            dom_star = (fields[2] == "*")
            dow_star = (fields[4] == "*")

            dt = datetime.datetime.strptime(after_iso, "%Y-%m-%dT%H:%M") + datetime.timedelta(minutes=1)
            limit = dt + datetime.timedelta(days=366 * 8)
            while dt <= limit:
                if dt.month not in mons:
                    # jump to 1st of next month
                    ny = dt.year + (1 if dt.month == 12 else 0)
                    nm = 1 if dt.month == 12 else dt.month + 1
                    dt = datetime.datetime(ny, nm, 1, 0, 0)
                    continue
                dow = (dt.weekday() + 1) % 7  # Python Mon=0..Sun=6 -> Sun=0..Sat=6
                dom_ok = dt.day in doms
                dow_ok = dow in dows
                day_ok = (dom_ok or dow_ok) if (not dom_star and not dow_star) else (dom_ok and dow_ok)
                if not day_ok:
                    dt = datetime.datetime(dt.year, dt.month, dt.day, 0, 0) + datetime.timedelta(days=1)
                    continue
                if dt.hour not in hrs:
                    dt = datetime.datetime(dt.year, dt.month, dt.day, dt.hour, 0) + datetime.timedelta(hours=1)
                    continue
                if dt.minute not in mins:
                    dt += datetime.timedelta(minutes=1)
                    continue
                return dt.strftime("%Y-%m-%dT%H:%M")
            raise ValueError("no match within 8 years")
    """)
    test_tc5 = textwrap.dedent("""
        def run_tests():
            assert next_cron_match("*/15 9-17 * * 1-5", "2026-12-04T17:45") == "2026-12-07T09:00"
            # Leap day Feb 29 (2026 -> 2028)
            assert next_cron_match("30 14 29 2 *", "2026-01-01T00:00") == "2028-02-29T14:30"
            # Strictly AFTER after_iso
            assert next_cron_match("0 12 * * *", "2026-12-06T12:00") == "2026-12-07T12:00"
            # Vixie OR semantics when BOTH dom and dow are restricted: 15th OR Sunday (2026-12-06 is Sunday!)
            assert next_cron_match("0 8 15 * 0", "2026-12-06T07:00") == "2026-12-06T08:00"
            assert next_cron_match("0 8 15 * 0", "2026-12-14T09:00") == "2026-12-15T08:00"
            for bad in ["* * *", "60 * * * *", "* * 32 * *", "0 0 31 2 *"]:
                try:
                    next_cron_match(bad, "2026-01-01T00:00"); assert False
                except ValueError:
                    pass
    """)
    verify_code_reference(ref_tc5, test_tc5, "test_code_05")
    problems.append({
        "id": "test_code_05",
        "split": "test_sealed",
        "category": "coding",
        "verifier": "python_unittest",
        "prompt": (
            "Write a pure-Python function `next_cron_match(cron_expr: str, after_iso: str) -> str` finding the earliest timestamp STRICTLY AFTER `after_iso` (`YYYY-MM-DDTHH:MM`) matching a 5-field cron expression (`min hour dom mon dow`, with `dow` 0=Sunday..6=Saturday).\n"
            "- Supports `*`, lists `,`, ranges `a-b`, and steps `/k` (e.g., `*/15`, `10-30/5`, `5/10`).\n"
            "- Follow standard Vixie cron day semantics: if BOTH `dom` and `dow` are non-`*`, match if EITHER holds; otherwise both must hold.\n"
            "- Must handle leap years (e.g., Feb 29) cleanly and raise `ValueError` on malformed syntax, out-of-range fields, or impossible dates (like Feb 31) within 8 years.\n"
            "Output your complete implementation in a single ```python ... ``` code block."
        ),
        "test_code": test_tc5,
    })

    # ---- TEST LOGIC / PLANNING (3) ----
    # test_logic_01: 6 servers assigned to racks 1..6 (unique proven)
    srvs = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
    sols_tl1 = []
    for perm in itertools.permutations(range(1, 7)):
        p = dict(zip(srvs, perm))
        if not (p["Beta"] < p["Delta"] < p["Zeta"]): continue
        if abs(p["Alpha"] - p["Gamma"]) != 1: continue
        if abs(p["Epsilon"] - p["Delta"]) != 2: continue
        if p["Gamma"] < p["Beta"]: continue
        if p["Zeta"] == 6: continue
        if p["Alpha"] % 2 != 1: continue
        if p["Epsilon"] % 2 != 1: continue
        sols_tl1.append(p)
    assert len(sols_tl1) == 1, f"tl1 got {len(sols_tl1)}: {sols_tl1}"
    problems.append({
        "id": "test_logic_01",
        "split": "test_sealed",
        "category": "logic_planning",
        "verifier": "exact_json",
        "prompt": (
            "Six servers — Alpha, Beta, Gamma, Delta, Epsilon, and Zeta — must each be placed in a distinct rack in {1, 2, 3, 4, 5, 6}.\n"
            "Constraints:\n"
            "1. Beta < Delta < Zeta.\n"
            "2. |Alpha - Gamma| = 1.\n"
            "3. |Epsilon - Delta| = 2.\n"
            "4. Gamma > Beta.\n"
            "5. Zeta is NOT in rack 6.\n"
            "6. Alpha is in an odd-numbered rack.\n"
            "7. Epsilon is in an odd-numbered rack.\n"
            "Find the unique valid placement. End with a single line:\n"
            'FINAL_JSON: {"Alpha": ..., "Beta": ..., "Gamma": ..., "Delta": ..., "Epsilon": ..., "Zeta": ...}'
        ),
        "ground_truth": sols_tl1[0],
    })

    # test_logic_02: Battery-constrained routing with 2 stops & charger
    import heapq
    edges_tl2 = {
        "S": [("A", 4, 3), ("B", 2, 4)],
        "A": [("C", 5, 4), ("R", 3, 2)],
        "B": [("A", 2, 1), ("R", 4, 3), ("D", 5, 4)],
        "R": [("C", 4, 3), ("D", 3, 3), ("B", 2, 2)],
        "C": [("D", 4, 4), ("T", 3, 3), ("R", 2, 2)],
        "D": [("C", 3, 3), ("T", 4, 4), ("R", 3, 2)],
        "T": [],
    }
    def solve_route2():
        idx_map = {"C": 0, "D": 1}
        pq = [(0, "S", 0, 6)]
        best = {}
        while pq:
            t, u, mask, bat = heapq.heappop(pq)
            if u in idx_map: mask |= (1 << idx_map[u])
            st = (u, mask, bat)
            if st in best and best[st] <= t: continue
            best[st] = t
            if u == "T" and mask == 3: return t
            if u == "R" and bat < 7:
                heapq.heappush(pq, (t + 5, u, mask, 7))
            for v, dt, cost in edges_tl2[u]:
                if bat >= cost:
                    heapq.heappush(pq, (t + dt, v, mask, bat - cost))
        raise AssertionError("no route")
    opt_tl2 = solve_route2()
    problems.append({
        "id": "test_logic_02",
        "split": "test_sealed",
        "category": "logic_planning",
        "verifier": "exact_int",
        "prompt": (
            "A rover starts at S with battery 6 (max capacity 7), must visit BOTH C and D (in any order), and finish at T.\n"
            "Directed edges `U -> V (time, battery_cost)`:\n"
            "- S -> A (4, 3), S -> B (2, 4)\n"
            "- A -> C (5, 4), A -> R (3, 2)\n"
            "- B -> A (2, 1), B -> R (4, 3), B -> D (5, 4)\n"
            "- R -> C (4, 3), R -> D (3, 3), R -> B (2, 2)\n"
            "- C -> D (4, 4), C -> T (3, 3), C -> R (2, 2)\n"
            "- D -> C (3, 3), D -> T (4, 4), D -> R (3, 2)\n"
            "At charging station R, the rover may optionally recharge to full battery 7 at a flat cost of 5 time units.\n"
            "Compute the exact minimum total elapsed time to reach T after visiting both C and D.\n"
            "End your response with a single line: FINAL_ANSWER: <integer>"
        ),
        "ground_truth": str(opt_tl2),
    })

    # test_logic_03: 5-person Knight/Knave/Alternator puzzle
    names_tl3 = ["A", "B", "C", "D", "E"]
    def check_tl3(r):
        ks = sum(1 for v in r.values() if v == "K")
        ns = sum(1 for v in r.values() if v == "N")
        stmts = {
            "A": (ns == 2, r["B"] == "K"),
            "B": (r["C"] == "N", r["D"] == r["E"]),
            "C": (ks >= 2, r["A"] == "A"),
            "D": (r["B"] != "N", r["E"] == "K"),
            "E": (r["C"] == "A", r["A"] != r["D"]),
        }
        for name, (s1, s2) in stmts.items():
            role = r[name]
            if role == "K" and not (s1 and s2): return False
            if role == "N" and not ((not s1) and (not s2)): return False
            if role == "A" and not (s1 != s2): return False
        return True
    sols_tl3 = [dict(zip(names_tl3, c)) for c in itertools.product(("K", "N", "A"), repeat=5) if check_tl3(dict(zip(names_tl3, c)))]
    extra_tl3 = ""
    if len(sols_tl3) != 1:
        for clue, fn in [
            ("Additionally, you know there is at least one Knight and E is NOT an Alternator.", lambda d: "K" in d.values() and d["E"] != "A"),
            ("Additionally, you know B is a Knight.", lambda d: d["B"] == "K"),
            ("Additionally, you know D is NOT a Knave and there are exactly two Knights.", lambda d: d["D"] != "N" and list(d.values()).count("K") == 2),
            ("Additionally, you know there is exactly one Knight.", lambda d: list(d.values()).count("K") == 1),
        ]:
            sub = [d for d in sols_tl3 if fn(d)]
            if len(sub) == 1:
                sols_tl3 = sub; extra_tl3 = "\n" + clue; break
    assert len(sols_tl3) == 1, f"tl3 got {len(sols_tl3)}: {sols_tl3}"
    problems.append({
        "id": "test_logic_03",
        "split": "test_sealed",
        "category": "logic_planning",
        "verifier": "exact_json",
        "prompt": (
            "Five people (A, B, C, D, E) each have one role: Knight ('K': both true), Knave ('N': both false), Alternator ('A': exactly one true).\n"
            "Statements:\n"
            "- A: (1) 'Exactly two of us are Knaves.' (2) 'B is a Knight.'\n"
            "- B: (1) 'C is a Knave.' (2) 'D and E have the same role.'\n"
            "- C: (1) 'At least two of us are Knights.' (2) 'A is an Alternator.'\n"
            "- D: (1) 'B is not a Knave.' (2) 'E is a Knight.'\n"
            "- E: (1) 'C is an Alternator.' (2) 'A and D have different roles.'"
            + extra_tl3
            + "\nDetermine the unique role of each person. End with a single line:\n"
            'FINAL_JSON: {"A": "...", "B": "...", "C": "...", "D": "...", "E": "..."}'
        ),
        "ground_truth": sols_tl3[0],
    })

    # ---- TEST ERROR DETECTION (4, incl. 1 CLEAN DECOY) ----
    problems.append({
        "id": "test_audit_01",
        "split": "test_sealed",
        "category": "error_detection",
        "verifier": "audit_checklist",
        "prompt": textwrap.dedent("""
            Audit the following Python sliding-window median tracker for genuine correctness bugs:

            ```python
            import heapq

            class SlidingMedian:
                def __init__(self, k: int):
                    self.k = k
                    self.lo = []  # max-heap via negation
                    self.hi = []  # min-heap
                    self.delayed = {}
                    self.win = []

                def _prune(self, heap, is_lo):
                    while heap:
                        val = -heap[0] if is_lo else heap[0]
                        if self.delayed.get(val, 0) > 0:
                            self.delayed[val] -= 1
                            heapq.heappop(heap)
                        else:
                            break

                def add(self, x: int):
                    self.win.append(x)
                    if not self.lo or x <= -self.lo[0]:
                        heapq.heappush(self.lo, -x)
                    else:
                        heapq.heappush(self.hi, x)
                    if len(self.win) > self.k:
                        old = self.win.pop(0)
                        self.delayed[old] = self.delayed.get(old, 0) + 1
                    # Rebalance using len(lo) and len(hi)
                    while len(self.lo) > len(self.hi) + 1:
                        heapq.heappush(self.hi, -heapq.heappop(self.lo))
                    while len(self.hi) > len(self.lo):
                        heapq.heappush(self.lo, -heapq.heappop(self.hi))
                    self._prune(self.lo, True)
                    self._prune(self.hi, False)

                def median(self) -> float:
                    if self.k % 2 == 1:
                        return float(-self.lo[0])
                    return (-self.lo[0] + self.hi[0]) / 2.0
            ```

            End with a JSON block:
            ```json
            {"has_bugs": true, "bug_count": <int>, "bugs": [{"id": "...", "summary": "...", "trigger": "..."}]}
            ```
        """).strip(),
        "ground_truth": {
            "has_bugs": True,
            "required_defects": [
                {"id": "raw_heap_len_includes_delayed", "keywords": ["delayed", "len(self.lo)", "effective size", "logical size", "lazy", "rebalance"]},
                {"id": "prune_after_rebalance_or_wrong_heap", "keywords": ["prune", "before", "after", "balance", "pop", "deleted"]},
                {"id": "median_before_k_elements", "keywords": ["len(self.win) < self.k", "fewer than k", "before k", "empty", "even"]},
            ],
            "min_recall_for_pass": 2,
        },
    })

    problems.append({
        "id": "test_audit_02",
        "split": "test_sealed",
        "category": "error_detection",
        "verifier": "audit_checklist",
        "prompt": textwrap.dedent("""
            Audit the following mathematical proof for logical errors and give a concrete counterexample:

            Claim: If f_n: [0, 1] -> R is a sequence of continuous functions converging pointwise to a continuous function f on [0, 1], then lim_{n->inf} integral_0^1 f_n(x) dx = integral_0^1 f(x) dx.

            Proof:
            Step 1. Since [0, 1] is compact and each f_n and f is continuous, each f_n is bounded on [0, 1].
            Step 2. Let M = sup_{n>=1} sup_{x in [0,1]} |f_n(x)|. Because each f_n is bounded and f_n(x) -> f(x) pointwise, M is finite.
            Step 3. Thus |f_n(x)| <= M on [0, 1] for all n, and the constant function M is integrable on [0, 1].
            Step 4. By the Dominated Convergence Theorem, lim_{n->inf} integral_0^1 f_n(x) dx = integral_0^1 f(x) dx. QED.

            End with a JSON block:
            ```json
            {"has_bugs": true, "invalid_steps": [2], "counterexample": "...", "summary": "..."}
            ```
        """).strip(),
        "ground_truth": {
            "has_bugs": True,
            "required_defects": [
                {"id": "step2_uniform_bound_false", "keywords": ["step 2", "unbounded", "spike", "tent", "triangle", "n^2", "2n", "uniform", "infinite"]},
            ],
            "min_recall_for_pass": 1,
        },
    })

    problems.append({
        "id": "test_audit_03",
        "split": "test_sealed",
        "category": "error_detection",
        "verifier": "audit_checklist",
        "prompt": textwrap.dedent("""
            Audit this local backup & encryption tool specification for genuine security/correctness flaws:

            Spec:
            - Encrypts each 4 KB file block with AES-256-GCM using a single user master key derived via SHA-256(password) (no salt) and a deterministic nonce = block_index (0, 1, 2, ...) so incremental re-encryption of modified blocks stays idempotent.
            - Writes updated encrypted blocks in place directly over the backup file without staging/fsync; writes the new manifest header at offset 0 first, then updates data blocks.

            Identify ALL concrete flaws. End with a JSON block:
            ```json
            {"has_bugs": true, "bug_count": <int>, "bugs": [{"id": "...", "summary": "..."}]}
            ```
        """).strip(),
        "ground_truth": {
            "has_bugs": True,
            "required_defects": [
                {"id": "gcm_nonce_reuse", "keywords": ["nonce", "reuse", "gcm", "block_index", "incremental", "xor", "auth", "forge"]},
                {"id": "weak_kdf_unsalted_sha256", "keywords": ["sha-256", "salt", "kdf", "argon2", "scrypt", "pbkdf2", "brute"]},
                {"id": "crash_corruption_in_place", "keywords": ["in place", "crash", "corrupt", "atomic", "fsync", "manifest", "torn"]},
            ],
            "min_recall_for_pass": 3,
        },
    })

    # test_audit_04: CLEAN DECOY — 100% verified bug-free KMP string search
    decoy_t4 = textwrap.dedent("""
        def kmp_find_all(text: str, pattern: str) -> list:
            if not pattern:
                return list(range(len(text) + 1))
            m = len(pattern)
            lps = [0] * m
            j = 0
            for i in range(1, m):
                while j > 0 and pattern[i] != pattern[j]:
                    j = lps[j - 1]
                if pattern[i] == pattern[j]:
                    j += 1
                    lps[i] = j
            matches = []
            j = 0
            for i, ch in enumerate(text):
                while j > 0 and ch != pattern[j]:
                    j = lps[j - 1]
                if ch == pattern[j]:
                    j += 1
                    if j == m:
                        matches.append(i - m + 1)
                        j = lps[j - 1]
            return matches
    """)
    decoy_t4_test = textwrap.dedent("""
        import random
        def run_tests():
            rng = random.Random(99)
            for _ in range(200):
                t = "".join(rng.choice("ab") for _ in range(rng.randint(0, 25)))
                p = "".join(rng.choice("ab") for _ in range(rng.randint(0, 6)))
                expected = [i for i in range(len(t) - len(p) + 1) if t[i:i+len(p)] == p]
                assert kmp_find_all(t, p) == expected
    """)
    verify_code_reference(decoy_t4, decoy_t4_test, "test_audit_04_decoy")
    problems.append({
        "id": "test_audit_04",
        "split": "test_sealed",
        "category": "error_detection",
        "verifier": "audit_clean_decoy",
        "prompt": (
            "Audit this Python KMP string-matching function (including overlapping matches, empty pattern, empty text, and fallback transitions) for genuine correctness bugs.\n"
            "IMPORTANT: Only report genuine bugs. If it is completely bug-free, set `has_bugs` to `false`.\n\n"
            "```python\n" + decoy_t4.strip() + "\n```\n\n"
            "End with a JSON block:\n"
            '```json\n{"has_bugs": false, "bug_count": 0, "bugs": []}\n```'
        ),
        "ground_truth": {"has_bugs": False},
    })

    # ---- TEST ONE-SHOT DELIVERABLES & CREATIVE PLANNING (3) ----
    problems.append({
        "id": "test_deliv_01",
        "split": "test_sealed",
        "category": "deliverable_creative",
        "verifier": "html_svg_validator",
        "prompt": (
            "Build a single, completely self-contained HTML file (no external CDNs/scripts/fonts) featuring an "
            "interactive animated SVG **Double Pendulum & Phase-Trail Simulator** using 4th-order Runge-Kutta (RK4) physics.\n"
            "Hard requirements:\n"
            "1. Complete valid HTML5 document containing `<svg id=\"pendulum\" viewBox=\"0 0 800 600\">`.\n"
            "2. Accurate RK4 equations of motion for two linked masses, drawing pivot, both rods, both bobs, and a fading SVG polyline trail (`id=\"trail\"`) of the lower bob.\n"
            "3. Interactive controls: Play/Pause button (`id=\"btn-toggle\"`), Reset button (`id=\"btn-reset\"`), gravity slider (`id=\"gravity-slider\"`), and live total mechanical energy readout (`id=\"energy-readout\"`).\n"
            "4. Zero JS syntax errors and stable fixed-timestep integration without divergence.\n"
            "Output ONLY the complete HTML inside a single ```html ... ``` code block."
        ),
        "ground_truth": {
            "required_ids": ["pendulum", "trail", "btn-toggle", "btn-reset", "gravity-slider", "energy-readout"],
            "required_substrings": ["viewBox=\"0 0 800 600\"", "requestAnimationFrame", "<svg", "</svg>", "</html>"],
            "forbidden_substrings": ["https://", "http://"],
        },
    })

    problems.append({
        "id": "test_deliv_02",
        "split": "test_sealed",
        "category": "deliverable_creative",
        "verifier": "rubric_blind",
        "prompt": (
            "Design a deterministic, crash-safe local write-ahead log (WAL) + incremental snapshot storage engine "
            "for an embedded medical telemetry device with 64 MB RAM, a 16 GB industrial SD card (limited to 3,000 P/E cycles), "
            "and sudden unannounced power loss.\n"
            "Hard constraints:\n"
            "1. Sustained write rate is 200 records/sec (64 bytes/record); must survive >= 5 years without exceeding SD card wear budget (show explicit write-amplification & TBW math!).\n"
            "2. Zero silent corruption or torn-record acceptance on power loss at ANY single-sector write boundary.\n"
            "3. Cold recovery time after crash MUST be < 2 seconds.\n"
            "4. Specify exact binary frame format (magic, sequence, CRC32C, length), commit/checkpoint protocol, wear-leveling math, and 3 concrete corner-case crash scenarios."
        ),
        "ground_truth": {
            "rubric_checks": [
                "explicit_5yr_write_amplification_tbw_math",
                "binary_frame_crc_and_torn_write_detection",
                "recovery_under_2s_checkpoint_bounds",
                "three_crash_scenarios",
            ]
        },
    })

    problems.append({
        "id": "test_deliv_03",
        "split": "test_sealed",
        "category": "deliverable_creative",
        "verifier": "rubric_blind",
        "prompt": (
            "Creative Scientific Engineering Problem: You need to measure the exact mass and internal center-of-mass offset "
            "of a sealed, irregular rigid satellite payload (mass ~5-15 kg) inside a zero-gravity orbital cabin using ONLY:\n"
            "- Two calibrated linear springs of known stiffness k (N/m) and negligible mass,\n"
            "- A smartphone IMU (3-axis accelerometer + 3-axis gyroscope at 200 Hz),\n"
            "- Rigid mounting brackets and a ruler.\n"
            "Design a complete mechanical setup and mathematical inversion procedure that recovers total mass m, 3D center-of-mass vector r_cm, "
            "and principal moments of inertia (I_xx, I_yy, I_zz) from free-oscillation time series.\n"
            "Include exact equations of motion, how to separate translational vs rotational coupled modes, error/sensitivity analysis, and a verification test."
        ),
        "ground_truth": {
            "rubric_checks": [
                "zero_g_spring_oscillation_mass_equation",
                "coupled_translation_rotation_separation",
                "3d_com_and_inertia_identifiability",
                "imu_error_sensitivity_and_verification",
            ]
        },
    })

    assert len(problems) == 20, f"Expected 20 test problems, got {len(problems)}"
    return problems


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    dev = build_dev_problems()
    test = build_sealed_test_problems()

    dev_path = OUT_DIR / "dev_v1.json"
    test_path = OUT_DIR / "test_v1_sealed.json"
    dev_path.write_text(json.dumps(dev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    test_path.write_text(json.dumps(test, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "dev_v1.json": {"count": len(dev), "sha256": sha256_file(dev_path)},
        "test_v1_sealed.json": {"count": len(test), "sha256": sha256_file(test_path), "sealed": True},
    }
    manifest_path = OUT_DIR / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("VERIFIED & FROZEN:")
    print(json.dumps(manifest, indent=2))
    print("Dev math/logic answers preview:", [(p["id"], p["ground_truth"]) for p in dev if p["category"] in ("math_science", "logic_planning")])


if __name__ == "__main__":
    main()
