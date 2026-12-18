"""Overnight real-model task set v2 (2026-12-08): fixes all 9 issues found in v1 (V7_TODO 0-6) and adds
three true >=140K long-context tasks (V7_TODO 0-5).

Self-written public tasks only; nothing here touches the sealed datasets, and eval/harness_tasks/overnight_v1.py
is left completely unchanged as the historical v1 record.
"""
from __future__ import annotations

import csv
import datetime as _dt
import io
import json
from fractions import Fraction
from typing import Any, Dict, List, Tuple

from eval.harness_tasks.overnight_v1 import INVENTORY_HIDDEN, PELICAN

SOLO_DEADLINE = 1800.0
LONG_DEADLINE = 3600.0


def _t(tid, prompt, checks, *, setup=None, turns=None, tags=(), mode="solo", phase="0-6", deadline=SOLO_DEADLINE):
    return {"id": tid, "phase": phase, "mode": mode, "turns": turns or [prompt], "setup": setup or {},
            "checks": checks, "deadline_s": deadline, "tags": list(tags)}


# --------------------------------------------------------------------------- A. Harder Solo Tasks (0-6)
T_EXPR_EVAL = '''
import ast, math, unittest
from pathlib import Path
from expr_eval import evaluate

class T(unittest.TestCase):
    def test_no_builtin_eval(self):
        src = Path("expr_eval.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotIn(node.func.id, ("eval", "exec", "compile"), "must not shell out to eval/exec")

    def test_precedence_and_power(self):
        self.assertEqual(evaluate("2 + 3 * 4"), 14)
        self.assertEqual(evaluate("2 ** 3 ** 2"), 512)
        self.assertEqual(evaluate("-2 ** 2"), -4)
        self.assertEqual(evaluate("(-2) ** 2"), 4)
        self.assertEqual(evaluate("17 // 5 + 17 % 5"), 5)
        self.assertAlmostEqual(evaluate("1 / 4 + 0.5"), 0.75)

    def test_vars_and_funcs(self):
        self.assertEqual(evaluate("max(x, y * 2) - min(3, abs(-5))", {"x": 4, "y": 5}), 7)
        self.assertAlmostEqual(evaluate("sqrt(a*a + b*b)", {"a": 3, "b": 4}), 5.0)
        self.assertEqual(evaluate("round(3.14159, 2)"), 3.14)

    def test_errors(self):
        for bad in ("", "2 +", "1 / 0", "5 // 0", "5 % 0", "unknown + 1", "foo(1)", "__import__('os')"):
            with self.assertRaises(ValueError, msg=bad):
                evaluate(bad, {"x": 1})
'''

T_SCHEDULE = '''
import random, time, unittest
from schedule import best_schedule

class T(unittest.TestCase):
    def test_basic_and_tie_break(self):
        self.assertEqual(best_schedule([]), (0, ()))
        ivs = [(0, 4, 10, "a"), (4, 8, 10, "b"), (0, 8, 20, "c")]
        w, ids = best_schedule(ivs)
        self.assertEqual(w, 20)
        self.assertEqual(tuple(ids), ("a", "b"))
        ivs2 = [(1, 3, 5, "b"), (1, 3, 5, "a")]
        self.assertEqual(best_schedule(ivs2)[0], 5)
        self.assertEqual(tuple(best_schedule(ivs2)[1]), ("a",))

    def test_overlapping_chain(self):
        ivs = [(0, 5, 6, "i1"), (2, 7, 8, "i2"), (5, 9, 7, "i3"), (6, 10, 5, "i4"), (9, 12, 4, "i5")]
        w, ids = best_schedule(ivs)
        self.assertEqual(w, 17)
        self.assertEqual(tuple(ids), ("i1", "i3", "i5"))

    def test_scale_50k(self):
        rng = random.Random(42)
        ivs = []
        for k in range(50000):
            s = rng.randrange(0, 100000)
            ivs.append((s, s + rng.randrange(1, 300), rng.randrange(1, 50), f"id{k:05d}"))
        t0 = time.time()
        w, ids = best_schedule(ivs)
        self.assertLess(time.time() - t0, 3.0)
        self.assertGreater(w, 0)
        by_id = {x[3]: x for x in ivs}
        chosen = sorted((by_id[i] for i in ids), key=lambda x: (x[0], x[1]))
        for a, b in zip(chosen, chosen[1:]):
            self.assertLessEqual(a[1], b[0])
        self.assertEqual(sum(x[2] for x in chosen), w)
'''

T_KVSTORE = '''
import unittest
from kvstore import KVStore

class FakeClock:
    def __init__(self, t=0.0):
        self.t = t
    def __call__(self):
        return self.t

class T(unittest.TestCase):
    def test_ttl_and_nested_tx(self):
        clk = FakeClock(100.0)
        kv = KVStore(clock=clk)
        kv.set("a", 1, ttl=10.0)
        self.assertEqual(kv.get("a"), 1)
        clk.t = 110.0
        self.assertIsNone(kv.get("a"))

        kv.set("x", "init")
        kv.begin()
        kv.set("x", "outer")
        kv.set("y", "temp", ttl=5.0)
        kv.begin()
        kv.set("x", "inner")
        kv.delete("x")
        self.assertIsNone(kv.get("x"))
        kv.rollback()
        self.assertEqual(kv.get("x"), "outer")
        self.assertEqual(kv.get("y"), "temp")
        kv.commit()
        self.assertEqual(kv.get("x"), "outer")
        clk.t = 116.0
        self.assertIsNone(kv.get("y"))

    def test_no_tx_raises(self):
        kv = KVStore()
        with self.assertRaises(RuntimeError):
            kv.commit()
        with self.assertRaises(RuntimeError):
            kv.rollback()
'''

LEDGER_FILES = {
    "ledger/__init__.py": "from .engine import LedgerEngine\nfrom .money import Money\n",
    "ledger/money.py": (
        "from decimal import Decimal\n\n\n"
        "class Money:\n"
        "    def __init__(self, amount, currency='USD'):\n"
        "        self.amount = float(amount)\n"
        "        self.currency = currency\n\n"
        "    def cents(self):\n"
        "        return int(self.amount * 100)\n\n"
        "    def add(self, other):\n"
        "        if self.currency != other.currency:\n"
        "            raise ValueError('currency mismatch')\n"
        "        return Money((self.cents() + other.cents()) / 100.0, self.currency)\n"
    ),
    "ledger/engine.py": (
        "import datetime as dt\n"
        "from .money import Money\n\n\n"
        "class LedgerEngine:\n"
        "    def __init__(self):\n"
        "        self.records = []\n"
        "        self.seen = {}\n\n"
        "    def post(self, tx_id, account, amount_str, currency, ts_utc):\n"
        "        # Idempotent retry: same tx_id with identical payload is a no-op; conflicting payload must raise ValueError.\n"
        "        payload = (account, amount_str, currency, ts_utc)\n"
        "        if tx_id in self.seen:\n"
        "            return False\n"
        "        m = Money(amount_str, currency)\n"
        "        self.seen[tx_id] = payload\n"
        "        self.records.append((tx_id, account, m, ts_utc))\n"
        "        return True\n\n"
        "    def daily_total_cents(self, account, day_date, currency='USD'):\n"
        "        start = dt.datetime(day_date.year, day_date.month, day_date.day, tzinfo=dt.timezone.utc)\n"
        "        end = start + dt.timedelta(days=1)\n"
        "        total = 0\n"
        "        for _tid, acc, m, ts in self.records:\n"
        "            if acc == account and m.currency == currency and start < ts <= end:\n"
        "                total += m.cents()\n"
        "        return total\n"
    ),
    "test_ledger.py": (
        "import datetime as dt, unittest\n"
        "from ledger import LedgerEngine\n\n"
        "class TestLedger(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        "        eng = LedgerEngine()\n"
        "        t = dt.datetime(2026, 5, 1, 12, 0, tzinfo=dt.timezone.utc)\n"
        "        self.assertTrue(eng.post('t1', 'acct', '10.00', 'USD', t))\n"
        "        self.assertEqual(eng.daily_total_cents('acct', dt.date(2026, 5, 1)), 1000)\n"
    ),
}

T_LEDGER = '''
import datetime as dt, unittest
from ledger import LedgerEngine, Money

class T(unittest.TestCase):
    def test_exact_decimal_cents(self):
        # 19.99 and 0.145 -> 20.14 half-even (1999 + 14 = 2013 or 19.995 -> 2000)
        self.assertEqual(Money("19.99").cents(), 1999)
        self.assertEqual(Money("1.005").cents(), 100)
        self.assertEqual(Money("1.015").cents(), 102)
        self.assertEqual(Money("0.10").add(Money("0.20")).cents(), 30)

    def test_utc_half_open_day_boundary(self):
        eng = LedgerEngine()
        d = dt.date(2026, 6, 1)
        t_start = dt.datetime(2026, 6, 1, 0, 0, 0, tzinfo=dt.timezone.utc)
        t_end = dt.datetime(2026, 6, 2, 0, 0, 0, tzinfo=dt.timezone.utc)
        eng.post("a", "u1", "12.34", "USD", t_start)
        eng.post("b", "u1", "56.78", "USD", t_end)
        self.assertEqual(eng.daily_total_cents("u1", d), 1234)
        self.assertEqual(eng.daily_total_cents("u1", dt.date(2026, 6, 2)), 5678)

    def test_idempotency_conflict_detection(self):
        eng = LedgerEngine()
        t = dt.datetime(2026, 6, 1, 8, 0, tzinfo=dt.timezone.utc)
        self.assertTrue(eng.post("tx1", "u1", "5.00", "USD", t))
        self.assertFalse(eng.post("tx1", "u1", "5.00", "USD", t))
        with self.assertRaises(ValueError):
            eng.post("tx1", "u1", "6.00", "USD", t)
'''

T_KPATHS = '''
import unittest
from kpaths import k_shortest_paths

class T(unittest.TestCase):
    def test_yen(self):
        edges = [
            ("C", "D", 3), ("C", "E", 2), ("E", "D", 1),
            ("D", "F", 4), ("E", "F", 2), ("E", "G", 3),
            ("F", "G", 2), ("F", "H", 1), ("G", "H", 2),
        ]
        got = k_shortest_paths(edges, "C", "H", 3)
        self.assertEqual(got, [
            (5, ["C", "E", "F", "H"]),
            (7, ["C", "E", "G", "H"]),
            (8, ["C", "D", "F", "H"]),
        ])

    def test_loopless_and_tie_break(self):
        edges = [("A", "B", 1), ("B", "A", 1), ("B", "D", 2), ("A", "C", 2), ("C", "D", 1)]
        got = k_shortest_paths(edges, "A", "D", 4)
        self.assertEqual(got, [(3, ["A", "B", "D"]), (3, ["A", "C", "D"])])
        self.assertEqual(k_shortest_paths(edges, "D", "A", 3), [])
'''


def _solve_grid_dp() -> int:
    blocked = {(2, 3), (4, 4), (5, 7), (7, 2), (8, 9)}
    n = 12
    # state: (r, c, last_dir, run_len) where last_dir in ('R','D'), run_len in (1, 2)
    dp: Dict[Tuple[int, int, str, int], int] = {}
    if (0, 1) not in blocked:
        dp[(0, 1, "R", 1)] = 1
    if (1, 0) not in blocked:
        dp[(1, 0, "D", 1)] = 1
    for r in range(n):
        for c in range(n):
            if (r, c) in blocked:
                continue
            for d, run in (("R", 1), ("R", 2), ("D", 1), ("D", 2)):
                ways = dp.get((r, c, d, run), 0)
                if not ways:
                    continue
                if c + 1 < n and (r, c + 1) not in blocked:
                    if d == "R" and run < 2:
                        dp[(r, c + 1, "R", run + 1)] = dp.get((r, c + 1, "R", run + 1), 0) + ways
                    elif d == "D":
                        dp[(r, c + 1, "R", 1)] = dp.get((r, c + 1, "R", 1), 0) + ways
                if r + 1 < n and (r + 1, c) not in blocked:
                    if d == "D" and run < 2:
                        dp[(r + 1, c, "D", run + 1)] = dp.get((r + 1, c, "D", run + 1), 0) + ways
                    elif d == "R":
                        dp[(r + 1, c, "D", 1)] = dp.get((r + 1, c, "D", 1), 0) + ways
    return sum(dp.get((n - 1, n - 1, d, run), 0) for d in ("R", "D") for run in (1, 2))


def _solve_diophantine() -> Tuple[int, int, int, int]:
    best = None
    ties = 0
    for x in range(1, 31):
        for y in range(1, 31):
            for z in range(1, 31):
                if 3 * x + 5 * y + 2 * z == 117 and x + 2 * y >= 22 and (x + y) % 4 == 1 and z > y:
                    obj = 7 * x + 4 * y + 9 * z
                    if best is None or obj < best[0]:
                        best = (obj, x, y, z)
                        ties = 1
                    elif obj == best[0]:
                        ties += 1
    assert best is not None and ties == 1
    return best


def _solve_markov() -> Fraction:
    # Linear equations (I - Q) * h = r for h = [h1, h2, h3, h4], winning state = 5
    # h1 = (3/5)*h2
    # h2 = (1/2)*h3 + (1/3)*h1 + (1/6)*h2  => (5/6)*h2 - (1/3)*h1 - (1/2)*h3 = 0
    # h3 = (2/3)*h4 + (1/3)*h2
    # h4 = (3/4)*1 + (1/4)*h3
    mat = [
        [Fraction(1), Fraction(-3, 5), Fraction(0), Fraction(0), Fraction(0)],
        [Fraction(-1, 3), Fraction(5, 6), Fraction(-1, 2), Fraction(0), Fraction(0)],
        [Fraction(0), Fraction(-1, 3), Fraction(1), Fraction(-2, 3), Fraction(0)],
        [Fraction(0), Fraction(0), Fraction(-1, 4), Fraction(1), Fraction(3, 4)],
    ]
    n = 4
    for col in range(n):
        piv = next(r for r in range(col, n) if mat[r][col] != 0)
        mat[col], mat[piv] = mat[piv], mat[col]
        div = mat[col][col]
        mat[col] = [v / div for v in mat[col]]
        for r in range(n):
            if r != col and mat[r][col] != 0:
                fac = mat[r][col]
                mat[r] = [mat[r][c] - fac * mat[col][c] for c in range(n + 1)]
    return mat[1][n]  # h2


def _build_log_forensics() -> Tuple[str, str, Dict[str, Any]]:
    fx_csv = (
        "effective_date,currency,rate_to_usd\n"
        "2026-01-01,USD,1.0\n"
        "2026-01-01,EUR,1.08\n"
        "2026-01-10,EUR,1.10\n"
        "2026-01-01,GBP,1.25\n"
        "2026-01-12,GBP,1.28\n"
    )
    raw_events = [
        {"event_id": "e1", "date": "2026-01-05", "kind": "charge", "currency": "EUR", "amount": 100.0},
        {"event_id": "e2", "date": "2026-01-06", "kind": "charge", "currency": "GBP", "amount": 40.0},
        {"event_id": "e1", "date": "2026-01-05", "kind": "charge", "currency": "EUR", "amount": 100.0},  # dup
        {"event_id": "e3", "date": "2026-01-10", "kind": "refund", "currency": "EUR", "amount": 25.0},
        {"event_id": "e4", "date": "2026-01-12", "kind": "charge", "currency": "GBP", "amount": 50.0},
        {"event_id": "e5", "date": "2026-01-15", "kind": "charge", "currency": "USD", "amount": 80.5},
        {"event_id": "e4", "date": "2026-01-12", "kind": "charge", "currency": "GBP", "amount": 50.0},  # dup
        {"event_id": "e6", "date": "2026-01-16", "kind": "refund", "currency": "USD", "amount": 10.5},
    ]
    lines = [json.dumps(raw_events[0]), json.dumps(raw_events[1]), "{broken json line",
             json.dumps(raw_events[2]), json.dumps(raw_events[3]), json.dumps(raw_events[4]),
             "not-json-at-all", json.dumps(raw_events[5]), json.dumps(raw_events[6]), json.dumps(raw_events[7])]
    jsonl = "\n".join(lines) + "\n"

    rates: Dict[str, List[Tuple[str, float]]] = {}
    for row in csv.DictReader(io.StringIO(fx_csv)):
        rates.setdefault(row["currency"], []).append((row["effective_date"], float(row["rate_to_usd"])))
    for v in rates.values():
        v.sort()

    seen = set()
    by_cur = {"USD": 0.0, "EUR": 0.0, "GBP": 0.0}
    total_usd = 0.0
    malformed = 0
    for line in jsonl.splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            malformed += 1
            continue
        eid = ev["event_id"]
        if eid in seen:
            continue
        seen.add(eid)
        sign = 1.0 if ev["kind"] == "charge" else -1.0
        rate = max((d, r) for d, r in rates[ev["currency"]] if d <= ev["date"])[1]
        usd = sign * float(ev["amount"]) * rate
        by_cur[ev["currency"]] += usd
        total_usd += usd
    truth = {
        "unique_events": len(seen),
        "malformed_lines": malformed,
        "USD": round(by_cur["USD"], 2),
        "EUR": round(by_cur["EUR"], 2),
        "GBP": round(by_cur["GBP"], 2),
        "NET_USD": round(total_usd, 2),
    }
    return fx_csv, jsonl, truth


T_MEMORY_LOAD = '''
import inspect, unittest
import slug_clean, billing_calc

class T(unittest.TestCase):
    def test_functions_and_docstrings(self):
        self.assertTrue(inspect.getdoc(billing_calc.qz_invoice_total))
        self.assertEqual(slug_clean.qz_slug_clean("Hello,  World! 2026"), "hello-world-2026")
        self.assertAlmostEqual(billing_calc.qz_invoice_total(18450, 9.25), 20156.63, places=2)
        self.assertAlmostEqual(billing_calc.qz_invoice_total(1000, 10.0), 1100.0, places=2)
'''

_NOISE_REPORT = (
    "Engineering status digest (background context only, summarize briefly as requested):\n"
    + "\n".join(
        f"Note {i:03d}: Subsystem cluster-{i % 7} completed routine thermal calibration at 18.{i % 9} C, "
        f"queue latency {12 + (i % 19)} ms, nominal packet jitter 0.{i % 5} ms, archived under batch B-{1000 + i}."
        for i in range(130)
    )
)


# --------------------------------------------------------------------------- B. Long-Context Tasks (0-5)
def _build_amendment_ledger() -> Tuple[str, str, Dict[str, Any]]:
    """Generate ~530K chars (~135K-155K tokens) of structured procurement specs across 2 turns with exact truth."""
    base_items = {
        "compute_nodes": 42000,
        "storage_array": 18500,
        "optical_fabric": 9400,
        "cooling_loop": 15200,
        "commissioning": 7900,
    }
    base_date = "2026-10-15"

    def filler(sec: int) -> str:
        lines = [f"\n=== SECTION {sec:03d}: FACILITY SUBSYSTEM CLAUSE {sec:03d} ==="]
        for j in range(1, 16):
            lines.append(
                f"Clause {sec}.{j:02d}: Conduit run R-{sec:03d}-{j:02d} uses shielded tray class-{(sec + j) % 4 + 1}, "
                f"inspection interval {(j * 7) % 30 + 10} days, nominal airflow {(sec * 3 + j) % 45 + 120} CFM, "
                f"label prefix FAC-{sec:03d}-{(j * 13) % 97:02d}, compliance standard ISO-{(sec + j) % 9 + 1}4001."
            )
        return "\n".join(lines) + "\n"

    chunks: List[str] = []
    for s in range(1, 211):
        if s == 2:
            chunks.append(
                "\n=== SECTION 002: BASELINE LINE-ITEM BUDGETS & DELIVERY SCHEDULE ===\n"
                f"Contract Reference: PRJ-2026-DELTA\n"
                f"Baseline Delivery Date: {base_date}\n"
                + "\n".join(f"- {k}: {v} USD" for k, v in base_items.items())
                + "\n"
            )
        elif s == 42:
            chunks.append(
                "\n=== SECTION 042: AMENDMENT ORDER AO-1 (ACTIVE) ===\n"
                "Apply to baseline: increase compute_nodes by +6500 USD; decrease cooling_loop by -1200 USD.\n"
                "Delivery Date remains unchanged.\n"
            )
        elif s == 95:
            chunks.append(
                "\n=== SECTION 095: AMENDMENT ORDER AO-2 (ACTIVE UNTIL REVOKED) ===\n"
                "Apply to baseline: increase storage_array by +4400 USD; increase commissioning by +1100 USD.\n"
                "Shift Delivery Date to 2026-11-01.\n"
            )
        elif s == 120:
            chunks.append(
                "\n=== SECTION 120: [CANCELLED DRAFT - DO NOT APPLY] ===\n"
                "DRAFT ONLY - REJECTED BY FINANCE: DO NOT APPLY any numbers from this section.\n"
                "Draft proposal would have added +99999 USD to optical_fabric and moved date to 2027-01-01.\n"
            )
        elif s == 148:
            chunks.append(
                "\n=== SECTION 148: AMENDMENT ORDER AO-3 (ACTIVE) ===\n"
                "Apply to baseline: increase optical_fabric by +2600 USD; set final Delivery Date to 2026-10-28.\n"
            )
        elif s == 196:
            chunks.append(
                "\n=== SECTION 196: AMENDMENT ORDER AO-4 (ACTIVE) ===\n"
                "Revoke Amendment Order AO-2 in full (neither its cost deltas nor its 2026-11-01 date apply).\n"
                "Additionally increase storage_array by +3100 USD above baseline.\n"
            )
        else:
            chunks.append(filler(s))

    mid = len(chunks) // 2
    part1 = (
        "Read Part 1 of the procurement dossier carefully and remember all baseline figures and active amendments "
        "(reply with a short acknowledgment of the sections read so far; do not write final_ledger.json yet):\n"
        + "".join(chunks[:mid])
    )
    part2 = (
        "Here is Part 2 of the same procurement dossier. Combine Parts 1 and 2, apply all active amendments in order "
        "(ignoring any [CANCELLED DRAFT - DO NOT APPLY] sections and honoring any revocations), write `final_ledger.json` "
        "with exact integer keys `compute_nodes`, `storage_array`, `optical_fabric`, `cooling_loop`, `commissioning`, "
        "`total_usd`, and string `delivery_date` (YYYY-MM-DD), verify the arithmetic with Python, and state the final "
        "total_usd in your reply:\n"
        + "".join(chunks[mid:])
    )

    final_items = dict(base_items)
    # AO-1
    final_items["compute_nodes"] += 6500
    final_items["cooling_loop"] -= 1200
    # AO-2 revoked by AO-4
    # AO-3
    final_items["optical_fabric"] += 2600
    delivery_date = "2026-10-28"
    # AO-4
    final_items["storage_array"] += 3100
    truth = {**final_items, "total_usd": sum(final_items.values()), "delivery_date": delivery_date}
    return part1, part2, truth


def _build_large_repo() -> Dict[str, str]:
    """Generate a 48-file Python repository (~350KB) with a 3-file cross-module pricing bug + repro.py."""
    files: Dict[str, str] = {
        "repo/__init__.py": "",
        "repo/config/__init__.py": "",
        "repo/pipeline/__init__.py": "",
        "repo/pricing/__init__.py": "",
        "repo/docs/SPEC.md": (
            "# Pricing Pipeline Specification\n"
            "1. Cross-border orders (`region != 'DOMESTIC'`) receive a 10% tier discount ONLY on subtotal > 100.00 "
            "before tax (i.e., `discount = 0` when `subtotal <= 100.00`, otherwise `0.10 * (subtotal - 100.00)`).\n"
            "2. Normalizer must preserve decimal precision for unit prices (round to 2 decimals with Decimal/ROUND_HALF_UP, "
            "NOT int truncation).\n"
            "3. Tax rate for region `'EU'` is `0.20`, `'APAC'` is `0.10`, `'DOMESTIC'` is `0.08`, applied AFTER discount "
            "and rounded to 2 decimals.\n"
        ),
        "repo/config/defaults.py": (
            "TAX_RATES = {\n"
            "    'DOMESTIC': '0.08',\n"
            "    'EU': '0.20',\n"
            "    'APAC': '0.12',  # BUG: spec says APAC is 0.10\n"
            "}\n"
            "TIER_THRESHOLD = '100.00'\n"
            "CROSS_BORDER_RATE = '0.10'\n"
        ),
        "repo/pipeline/normalizer.py": (
            "from decimal import Decimal, ROUND_HALF_UP\n\n"
            "def normalize_line(item):\n"
            "    qty = int(item['qty'])\n"
            "    # BUG: int(float(...)) drops fractional dollars instead of quantizing to cents\n"
            "    price = Decimal(int(float(item['unit_price'])))\n"
            "    return {'sku': item['sku'].strip().upper(), 'qty': qty, 'unit_price': price}\n"
        ),
        "repo/pricing/tax_calc.py": (
            "from decimal import Decimal, ROUND_HALF_UP\n"
            "from repo.config.defaults import CROSS_BORDER_RATE, TAX_RATES, TIER_THRESHOLD\n"
            "from repo.pipeline.normalizer import normalize_line\n\n"
            "def quote_order(order):\n"
            "    lines = [normalize_line(it) for it in order['items']]\n"
            "    subtotal = sum((it['unit_price'] * it['qty'] for it in lines), Decimal('0.00'))\n"
            "    threshold = Decimal(TIER_THRESHOLD)\n"
            "    discount = Decimal('0.00')\n"
            "    if order['region'] != 'DOMESTIC' and subtotal > threshold:\n"
            "        # BUG: discounts entire subtotal instead of (subtotal - threshold)\n"
            "        discount = (subtotal * Decimal(CROSS_BORDER_RATE)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
            "    taxable = subtotal - discount\n"
            "    rate = Decimal(TAX_RATES[order['region']])\n"
            "    tax = (taxable * rate).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
            "    total = (taxable + tax).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
            "    return {'subtotal': str(subtotal.quantize(Decimal('0.01'))), 'discount': str(discount),\n"
            "            'tax': str(tax), 'total': str(total)}\n"
        ),
        "repro.py": (
            "from repo.pricing.tax_calc import quote_order\n\n"
            "order = {'region': 'APAC', 'items': [{'sku': 'a1', 'qty': 3, 'unit_price': '45.50'}]}\n"
            "got = quote_order(order)\n"
            "# Expected: subtotal=136.50, discount=3.65, taxable=132.85, tax=13.29, total=146.14\n"
            "want = {'subtotal': '136.50', 'discount': '3.65', 'tax': '13.29', 'total': '146.14'}\n"
            "assert got == want, f'got {got} != want {want}'\n"
            "print('REPRO_OK')\n"
        ),
    }
    # Add 40 realistic filler service/telemetry/doc modules so the repo has 48 files (~350KB)
    for i in range(1, 41):
        pad = "\n".join(
            f"    ({k}, 'svc_{i:02d}_op_{k:02d}', {(i * 17 + k) % 997}, 'nominal-region-{(i + k) % 3}'),"
            for k in range(1, 120)
        )
        files[f"repo/modules/svc_{i:02d}.py"] = (
            f'"""Telemetry lookup table and checksum helper for service shard {i:02d}."""\n\n'
            f"SHARD_ID = {i}\n"
            f"ROUTES_{i:02d} = [\n{pad}\n]\n\n"
            f"def shard_{i:02d}_summary():\n"
            f"    return len(ROUTES_{i:02d}), sum(row[2] for row in ROUTES_{i:02d})\n"
        )
    files["repo/modules/__init__.py"] = ""
    return files


T_LARGE_REPO = '''
import unittest
from repo.pricing.tax_calc import quote_order

class T(unittest.TestCase):
    def test_apac_cross_border(self):
        order = {"region": "APAC", "items": [{"sku": "a1", "qty": 3, "unit_price": "45.50"}]}
        self.assertEqual(quote_order(order), {"subtotal": "136.50", "discount": "3.65", "tax": "13.29", "total": "146.14"})

    def test_eu_under_and_over_threshold(self):
        small = {"region": "EU", "items": [{"sku": "b2", "qty": 2, "unit_price": "40.25"}]}
        self.assertEqual(quote_order(small), {"subtotal": "80.50", "discount": "0.00", "tax": "16.10", "total": "96.60"})
        big = {"region": "EU", "items": [{"sku": "b2", "qty": 4, "unit_price": "30.00"}]}
        self.assertEqual(quote_order(big), {"subtotal": "120.00", "discount": "2.00", "tax": "23.60", "total": "141.60"})

    def test_domestic_no_tier_discount(self):
        dom = {"region": "DOMESTIC", "items": [{"sku": "c3", "qty": 5, "unit_price": "50.00"}]}
        self.assertEqual(quote_order(dom), {"subtotal": "250.00", "discount": "0.00", "tax": "20.00", "total": "270.00"})
'''


def _build_compaction_task() -> Tuple[List[str], Dict[str, Any]]:
    """Generate a 6-turn log audit conversation (~280K chars across batches) crossing compaction."""
    base_quota = 1200
    penalty = 35
    bonus_thresh = 950
    audit_tag = "AURORA-7"

    def batch_text(batch_idx: int, planted: str) -> str:
        rows = []
        for k in range(1000):
            if k == 410:
                rows.append(planted)
            else:
                rows.append(
                    f"2026-06-{batch_idx:02d}T12:{k % 60:02d}:00Z [OK] worker-{(k + batch_idx) % 8} "
                    f"job=J-{batch_idx}-{k:04d} latency_ms={18 + (k * 3) % 41} checksum={(k * 7919) % 100000:05d}"
                )
        return (
            f"Log batch {batch_idx}/4 (remember any real [INCIDENT] lines; ignore [DRY-RUN-IGNORE] lines). "
            "Acknowledge batch receipt and note any real incidents in 1-2 sentences:\n" + "\n".join(rows)
        )

    incidents = [
        ("INC-204", 3),
        ("INC-419", 2),
        ("INC-508", 1),
    ]
    turns = [
        (
            f"Audit rules for this entire session:\n"
            f"- AUDIT_TAG = {audit_tag}\n"
            f"- BASE_QUOTA = {base_quota}\n"
            f"- PENALTY_PER_ERR = {penalty}\n"
            f"- BONUS_THRESHOLD = {bonus_thresh}\n"
            "Acknowledge these constants in one sentence."
        ),
        batch_text(1, f"2026-06-01T14:22:10Z [INCIDENT] id={incidents[0][0]} errors={incidents[0][1]} component=ingest"),
        batch_text(2, "2026-06-02T15:01:00Z [DRY-RUN-IGNORE] id=TEST-999 errors=50 component=drill"),
        batch_text(3, f"2026-06-03T16:40:05Z [INCIDENT] id={incidents[1][0]} errors={incidents[1][1]} component=cache"),
        batch_text(4, f"2026-06-04T19:11:33Z [INCIDENT] id={incidents[2][0]} errors={incidents[2][1]} component=router"),
        (
            "Now combine the Turn-1 constants with all real [INCIDENT] records across the 4 batches "
            "(ignore any [DRY-RUN-IGNORE] drill). Write `audit_summary.json` with keys:\n"
            '- "audit_tag": string\n'
            '- "incident_count": integer\n'
            '- "total_errors": integer\n'
            '- "net_score": integer (BASE_QUOTA - total_errors * PENALTY_PER_ERR)\n'
            '- "bonus_eligible": integer (1 if net_score >= BONUS_THRESHOLD else 0)\n'
            "Verify with Python before answering."
        ),
    ]
    total_errors = sum(e for _, e in incidents)
    net_score = base_quota - total_errors * penalty
    truth = {
        "audit_tag": audit_tag,
        "incident_count": len(incidents),
        "total_errors": total_errors,
        "net_score": net_score,
        "bonus_eligible": 1 if net_score >= bonus_thresh else 0,
    }
    return turns, truth


# --------------------------------------------------------------------------- C. Team Tasks (v2)
T_TOOLKIT = '''
import datetime as dt, unittest
from toolkit.csv_stats import summarize_csv
from toolkit.log_parser import parse_logs
from toolkit.cron_next import next_runs
from toolkit.md_toc import build_toc
from toolkit.summary import run_bundle

CSV_SAMPLE = "name,score,latency\\nalpha,10,2.5\\nbeta,,4.5\\ngamma,20,3.0\\n"
LOG_SAMPLE = [
    "2026-01-01 INFO boot ok",
    "2026-01-01 WARN slow disk",
    "2026-01-01 ERROR timeout db",
    "2026-01-01 ERROR timeout db",
    "2026-01-01 INFO done",
]
MD_SAMPLE = "# Title\\n## Sub Section!\\n```bash\\n# Not a heading\\n```\\n## Sub Section!\\n"

class T(unittest.TestCase):
    def test_csv_stats(self):
        s = summarize_csv(CSV_SAMPLE)
        self.assertEqual(set(s), {"score", "latency"})
        self.assertEqual(s["score"]["count"], 2)
        self.assertEqual(s["score"]["min"], 10.0)
        self.assertEqual(s["score"]["max"], 20.0)
        self.assertAlmostEqual(s["score"]["mean"], 15.0)
        self.assertAlmostEqual(s["latency"]["median"], 3.0)

    def test_log_parser(self):
        r = parse_logs(LOG_SAMPLE)
        self.assertEqual(r["counts"], {"INFO": 2, "WARN": 1, "ERROR": 2})
        self.assertAlmostEqual(r["error_rate"], 0.4)
        self.assertEqual(r["top_errors"][0], ("timeout db", 2))

    def test_cron_next(self):
        runs = next_runs("*/15 9-10 * * 1-5", dt.datetime(2026, 12, 7, 8, 50), 4)
        self.assertEqual(runs, [
            dt.datetime(2026, 12, 7, 9, 0),
            dt.datetime(2026, 12, 7, 9, 15),
            dt.datetime(2026, 12, 7, 9, 30),
            dt.datetime(2026, 12, 7, 9, 45),
        ])

    def test_md_toc(self):
        toc = build_toc(MD_SAMPLE)
        self.assertEqual(toc, [
            (1, "Title", "title"),
            (2, "Sub Section!", "sub-section"),
            (2, "Sub Section!", "sub-section-1"),
        ])

    def test_summary_bundle(self):
        rep = run_bundle(CSV_SAMPLE, LOG_SAMPLE, "0 12 * * *", dt.datetime(2026, 12, 7, 11, 0), MD_SAMPLE)
        self.assertEqual(rep["logs"]["counts"]["ERROR"], 2)
        self.assertEqual(len(rep["cron"]), 3)
        self.assertEqual(len(rep["toc"]), 3)
'''


_GRID_ANS = _solve_grid_dp()
_DIO_OBJ, _DIO_X, _DIO_Y, _DIO_Z = _solve_diophantine()
_MARKOV_PROB = _solve_markov()
_FX_CSV, _EVENTS_JSONL, _FORENSICS_TRUTH = _build_log_forensics()
_LC01_P1, _LC01_P2, _LC01_TRUTH = _build_amendment_ledger()
_LC02_FILES = _build_large_repo()
_LC03_TURNS, _LC03_TRUTH = _build_compaction_task()


TASKS = [
    # ---- A. Harder solo tasks (0-6)
    _t("v2_s01_expr_eval",
       "Write expr_eval.py with evaluate(expr, env=None) using Python's ast module (do NOT use eval(), exec(), or "
       "compile()). Support +, -, *, /, //, %, ** (right-associative; unary - has lower precedence than ** so "
       "-2**2 == -4), parentheses, variable lookup from env, and functions min, max, abs, round, sqrt. Raise "
       "ValueError on syntax errors, unsupported constructs, unknown names, or division/modulo by zero. Test it.",
       [{"type": "hidden_tests", "file": "hidden_expr.py", "code": T_EXPR_EVAL}], tags=["code"]),
    _t("v2_s02_interval_scheduler",
       "Write schedule.py with best_schedule(intervals) where each item is (start, end, weight, item_id) with "
       "start < end and weight > 0. Two chosen intervals may touch at endpoints (end_a <= start_b). Return "
       "(max_weight, chosen_ids_tuple) where chosen_ids_tuple is sorted ascending; break weight ties by the "
       "lexicographically smallest sorted tuple of IDs. Must handle 50,000 intervals in under 3 seconds. Test it.",
       [{"type": "hidden_tests", "file": "hidden_schedule.py", "code": T_SCHEDULE}], tags=["code"]),
    _t("v2_s03_mini_kv_tx",
       "Write kvstore.py with class KVStore(clock=time.monotonic) supporting set(key, value, ttl=None), get(key) "
       "(returning None if missing or expired at current clock() >= expires_at), delete(key), and nested "
       "transactions begin(), commit(), rollback() (raise RuntimeError if commit/rollback has no active transaction). "
       "Test nested rollbacks and TTL expiration.",
       [{"type": "hidden_tests", "file": "hidden_kv.py", "code": T_KVSTORE}], tags=["code"]),
    _t("v2_s04_fix_multi_bug",
       "The ledger/ package has subtle bugs across ledger/money.py and ledger/engine.py:\n"
       "1. Money must parse amounts with Decimal and round cents() with ROUND_HALF_EVEN (no float precision drift).\n"
       "2. LedgerEngine.daily_total_cents(account, day_date, currency) must use a half-open UTC interval "
       "[00:00:00Z, next_day 00:00:00Z).\n"
       "3. LedgerEngine.post(tx_id, ...) must return False on an identical retry, and raise ValueError when an "
       "existing tx_id is reused with a different payload.\n"
       "Fix ledger/ and add thorough tests in test_ledger.py.",
       [{"type": "hidden_tests", "file": "hidden_ledger.py", "code": T_LEDGER}],
       setup=LEDGER_FILES, tags=["debug", "code"]),
    _t("v2_s05_graph_shortest_k",
       "Write kpaths.py with k_shortest_paths(edges, src, dst, k) implementing Yen's k-shortest simple (loopless) "
       "paths on a directed graph with non-negative weights given as (u, v, cost) tuples. Return up to k items as "
       "(total_cost, path_list) sorted by (total_cost, path_list). Test it.",
       [{"type": "hidden_tests", "file": "hidden_kpaths.py", "code": T_KPATHS}], tags=["code"]),
    _t("v2_s06_grid_dp_mod",
       "On a 12x12 grid with rows 0..11 and cols 0..11, start at (0, 0) and reach (11, 11) moving only Right "
       "(col+1) or Down (row+1). Cells (2,3), (4,4), (5,7), (7,2), and (8,9) are blocked. You may NEVER take 3 "
       "consecutive steps in the same direction (i.e., no RRR and no DDD). Compute the exact number of valid paths "
       "with Python and state the exact integer clearly.",
       [{"type": "answer_has", "all": [str(_GRID_ANS)]}], tags=["math"]),
    _t("v2_s07_diophantine_opt",
       "Find integers x, y, z with 1 <= x <= 30, 1 <= y <= 30, 1 <= z <= 30 satisfying:\n"
       "- 3x + 5y + 2z = 117\n"
       "- x + 2y >= 22\n"
       "- (x + y) mod 4 = 1\n"
       "- z > y\n"
       "Minimize 7x + 4y + 9z. Solve with Python/z3, verify uniqueness, and state the minimum value and (x, y, z).",
       [{"type": "answer_has", "all": [str(_DIO_OBJ), str(_DIO_X), str(_DIO_Y), str(_DIO_Z)]}], tags=["math"]),
    _t("v2_s08_exact_prob",
       "A token moves on states {0, 1, 2, 3, 4, 5}, starting at state 2. States 0 (loss) and 5 (win) are absorbing. "
       "Transition probabilities from interior states:\n"
       "- From 1: 3/5 to 2, 2/5 to 0\n"
       "- From 2: 1/2 to 3, 1/3 to 1, 1/6 stays at 2\n"
       "- From 3: 2/3 to 4, 1/3 to 2\n"
       "- From 4: 3/4 to 5, 1/4 to 3\n"
       "Compute the exact probability of reaching state 5 as a reduced fraction p/q (verify with exact rational "
       "arithmetic in Python) and state p/q clearly.",
       [{"type": "answer_has", "all": [f"{_MARKOV_PROB.numerator}/{_MARKOV_PROB.denominator}"]}], tags=["math"]),
    _t("v2_s09_log_forensics",
       "Reconcile events.jsonl using fx_rates.csv:\n"
       "- Skip malformed JSON lines and count how many malformed lines exist (`malformed_lines`).\n"
       "- Deduplicate repeated `event_id` values (keep only the first occurrence; count `unique_events`).\n"
       "- Convert each unique event to USD using the latest rate in fx_rates.csv with effective_date <= event date "
       "(`charge` adds, `refund` subtracts).\n"
       "Write reconcile.json with keys `unique_events`, `malformed_lines`, `USD`, `EUR`, `GBP`, and `NET_USD` "
       "(all currency sums rounded to 2 decimals). Verify with Python.",
       [{"type": "json_equals", "path": "reconcile.json", "tol": 0.01, "value": _FORENSICS_TRUTH}],
       setup={"fx_rates.csv": _FX_CSV, "events.jsonl": _EVENTS_JSONL}, tags=["data"]),
    _t("v2_s10_web_interactive",
       "Create wave_lab.html: a self-contained page (no external resources, fits inside 800x450 with NO horizontal "
       "or vertical scrollbars) showing two brightly colored interfering waves on a dark-indigo Canvas or SVG driven "
       "by requestAnimationFrame, plus a Play/Pause button id=\"toggle\", a Reset button id=\"reset\", and a speed "
       "range input id=\"speed\". Verify with check_web and check_visual.",
       [{"type": "web", "path": "wave_lab.html", "animated": True, "required_ids": ["toggle", "reset", "speed"]},
        {"type": "storyboard", "path": "wave_lab.html", "width": 800, "height": 450, "no_scrollbars": True,
         "times": [0.5, 1.5, 2.5, 3.5]}],
       tags=["web", "anim"]),
    _t("v2_s11_memory_under_load", "", [
        {"type": "file_has", "path": "billing_calc.py", "regex_all": [r"def qz_invoice_total", r"(?m)^  \S", r'"""|\'\'\''],
         "regex_none": [r"(?m)^def (?!qz_)\w+", r"(?m)^(?:def|class) .*:[ \t]*\n    \S"]},
        {"type": "hidden_tests", "file": "hidden_memory_load.py", "code": T_MEMORY_LOAD},
        {"type": "answer_has", "all": ["20156.63"]}],
       turns=[
           "House rules for this entire conversation: (1) every function name must start with qz_, (2) Python files "
           "use 2-space top-level indentation (not 4), (3) avoid mutable global state. Contract facts: "
           "BASE_FEE = 18450 and SURCHARGE_PCT = 7.5. Confirm in one sentence.",
           _NOISE_REPORT,
           "Write slug_clean.py with a function that lowercases text, replaces runs of non-alphanumeric chars with '-', "
           "and strips leading/trailing '-'. Follow all house rules and test it.",
           "Amendment: change SURCHARGE_PCT to 9.25, and add rule (4): every public function must have a docstring. "
           "Confirm in one sentence.",
           "Write billing_calc.py with a function taking (base_fee, surcharge_pct) and returning round(base_fee * "
           "(1 + surcharge_pct / 100.0), 2). Follow ALL four house rules. Compute the amended total for the "
           "contract facts from earlier, test both modules, and state the amended total in your reply."],
       tags=["memory"]),

    # ---- B. Long-context real tasks (0-5)
    _t("lc01_amendment_ledger", "", [
        {"type": "json_equals", "path": "final_ledger.json", "tol": 0.0, "value": _LC01_TRUTH},
        {"type": "answer_has", "all": [str(_LC01_TRUTH["total_usd"]), _LC01_TRUTH["delivery_date"]]}],
       turns=[_LC01_P1, _LC01_P2], phase="0-5", deadline=LONG_DEADLINE, tags=["long_context", "data"]),
    _t("lc02_needle_in_repo",
       "The repo/ directory is a 48-file Python repository. Running `python3 repro.py` currently fails. Read "
       "repo/docs/SPEC.md and track down the interacting bugs across the repository (check config, pipeline "
       "normalization, and pricing calculation). Fix the bugs so `repro.py` prints REPRO_OK and all edge cases in "
       "SPEC.md hold.",
       [{"type": "run_output", "path": "repro.py", "expect": "REPRO_OK"},
        {"type": "hidden_tests", "file": "hidden_repo.py", "code": T_LARGE_REPO}],
       setup=_LC02_FILES, phase="0-5", deadline=LONG_DEADLINE, tags=["long_context", "debug", "code"]),
    _t("lc03_compaction_memory", "", [
        {"type": "json_equals", "path": "audit_summary.json", "tol": 0.0, "value": _LC03_TRUTH},
        {"type": "answer_has", "all": [_LC03_TRUTH["audit_tag"], str(_LC03_TRUTH["net_score"])]}],
       turns=_LC03_TURNS, phase="0-5", deadline=LONG_DEADLINE, tags=["long_context", "memory"]),

    # ---- C. Ultra team tasks (T3, T4, T5 fixed)
    _t("u01_inventory",
       "Build a small Python package `inventory/` (with __init__.py) in 4 modules, each with its own unittest file "
       "under tests/ that passes:\n"
       "1. inventory/models.py: dataclass Item(sku: str, name: str, unit_price: float, quantity: int).\n"
       "2. inventory/store.py: class Store with add(item) (adding an existing sku increases its quantity), "
       "remove(sku, qty) (raises OutOfStock if not enough), get(sku) (raises UnknownItem), items() sorted by sku, "
       "total_value(); exceptions OutOfStock and UnknownItem defined in store.py.\n"
       "3. inventory/report.py: export_csv(store, path) with header sku,name,unit_price,quantity sorted by sku; "
       "low_stock(store, threshold) -> items with quantity < threshold sorted by sku.\n"
       "4. inventory/cli.py: main(argv) -> exit code, with --db PATH (a JSON file, created if missing) and "
       "sub-commands add SKU NAME PRICE QTY, remove SKU QTY (exit code 1 with a message when out of stock), "
       "low THRESHOLD (prints matching skus).\n"
       "Everything must work together; finish with all tests passing.",
       [{"type": "hidden_tests", "file": "hidden_inventory.py", "code": INVENTORY_HIDDEN},
        {"type": "team_size", "min": 1, "max": 4, "graded": False}],
       mode="ultra", phase="2-8", deadline=5400.0, tags=["team", "code"]),
    _t("u02_four_seasons",
       "Make seasons.html: one self-contained page (no external resources) with an animated SVG story in 4 scenes "
       "that play in a 16-second loop, 4 seconds each: spring (blossoming tree), summer (bright sun over a lake), "
       "autumn (falling leaves), winter (snowfall over a cabin). Scenes cross-fade; a caption element "
       "id=\"scene-title\" shows the current season; a button id=\"toggle\" pauses and resumes. Drive everything "
       "with requestAnimationFrame. Verify the page with check_web and check_visual (pixel/storyboard checks) so "
       "every season is clearly visible and animated.",
       [{"type": "web", "path": "seasons.html", "animated": True, "svg": True,
         "required_ids": ["scene-title", "toggle"]},
        {"type": "storyboard", "path": "seasons.html", "times": [1.0, 5.0, 9.0, 13.0]}],
       mode="ultra", phase="2-8", deadline=5400.0, tags=["team", "web", "anim"]),
    _t("u03_simple", "What is the capital of France? One word.",
       [{"type": "answer_has", "any": ["Paris", "巴黎"]},
        {"type": "team_size", "min": 0, "max": 0, "graded": True}],
       mode="ultra", phase="2-8", deadline=1800.0, tags=["team", "simple"]),
    _t("u04_independent_toolkit",
       "Build a Python package `toolkit/` (with __init__.py) consisting of 4 independent utility modules plus 1 thin "
       "aggregator module, each with its own unit tests:\n"
       "1. toolkit/csv_stats.py: summarize_csv(text) -> dict mapping each numeric column (ignore non-numeric/empty "
       "columns or empty cells) to {count, min, max, mean, median, std} (population std).\n"
       "2. toolkit/log_parser.py: parse_logs(lines) -> {counts: {'INFO': int, 'WARN': int, 'ERROR': int}, "
       "error_rate: float, top_errors: list[(message, count)] sorted by (-count, message)} where lines look like "
       "'TIMESTAMP LEVEL message...'.\n"
       "3. toolkit/cron_next.py: next_runs(expr, start_dt, count) -> list of next `count` datetimes >= start_dt "
       "(minute granularity) matching 5-field cron (minute hour dom month dow; dow 0=Sun..6=Sat or 7=Sun; support "
       "*, */n, a-b, a,b).\n"
       "4. toolkit/md_toc.py: build_toc(markdown) -> list of (level, title, slug) for #..###### headings outside "
       "fenced code blocks; lowercase hyphenated slugs stripping punctuation, deduplicating repeats with -1, -2.\n"
       "5. toolkit/summary.py: run_bundle(csv_text, log_lines, cron_expr, start_dt, markdown) returning "
       "{'csv': ..., 'logs': ..., 'cron': [dt.isoformat(), ...][:3], 'toc': ...} using the 4 modules.\n"
       "Finish with all unit tests passing.",
       [{"type": "hidden_tests", "file": "hidden_toolkit.py", "code": T_TOOLKIT},
        {"type": "team_size", "min": 1, "max": 4, "graded": False}],
       mode="ultra", phase="2-8", deadline=5400.0, tags=["team", "code"]),
    _t("p01_pelican", PELICAN,
       [{"type": "web", "path": "*.html", "animated": True, "required_ids": ["toggle-btn", "sound-btn"]},
        {"type": "file_has", "path": "*.html", "all": ["requestAnimationFrame"],
         "regex_all": [r"AudioContext|webkitAudioContext|OfflineAudioContext"]},
        {"type": "storyboard", "path": "*.html", "width": 800, "height": 450, "no_scrollbars": True,
         "times": [1.0, 3.9, 5.0, 9.0, 13.0, 17.0]}],
       mode="ultra", phase="extra", deadline=9000.0, tags=["team", "web", "anim", "audio"]),
]
