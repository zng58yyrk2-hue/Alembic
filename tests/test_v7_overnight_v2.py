"""Tests for V7_TODO 0-6 (overnight_v2 task suite), 0-5 (long-context tasks), and updated overnight_eval graders."""
import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.harness_tasks import overnight_v1, overnight_v2  # noqa: E402
from scripts import overnight_eval as ev  # noqa: E402
from src.harness import tools as T  # noqa: E402
from src.harness.workspace import MAX_FILES, MAX_TOTAL_BYTES, Workspace  # noqa: E402
from src.verifiers import browser_capture as bc  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402


class TaskSuiteIntegrityTests(unittest.TestCase):
    def test_schema_unique_ids_and_pelican_verbatim(self):
        ids = [t["id"] for t in overnight_v2.TASKS]
        self.assertEqual(len(ids), len(set(ids)), "task IDs must be unique")
        self.assertGreaterEqual(len(ids), 19)
        valid_checks = {"hidden_tests", "hidden_tests_glob", "answer_has", "file_has",
                        "run_output", "json_equals", "web", "team_size", "storyboard"}
        for t in overnight_v2.TASKS:
            self.assertIn(t["mode"], ("solo", "ultra"), t["id"])
            self.assertTrue(t["turns"] and all(isinstance(x, str) and x.strip() for x in t["turns"]), t["id"])
            self.assertTrue(t["checks"], t["id"])
            for c in t["checks"]:
                self.assertIn(c["type"], valid_checks, (t["id"], c))
        pel = next(t for t in overnight_v2.TASKS if t["id"] == "p01_pelican")
        self.assertEqual(pel["turns"][0], overnight_v1.PELICAN, "p01_pelican prompt must stay verbatim")

    def test_v2_source_never_references_sealed_sets(self):
        src = (ROOT / "eval/harness_tasks/overnight_v2.py").read_text(encoding="utf-8")
        self.assertNotIn("test_v1_sealed", src)
        self.assertNotIn("test_v2_sealed", src)

    def test_long_context_volumes_and_workspace_limits(self):
        by_id = {t["id"]: t for t in overnight_v2.TASKS}
        lc01_chars = sum(len(x) for x in by_id["lc01_amendment_ledger"]["turns"])
        self.assertGreaterEqual(lc01_chars, 480_000)
        self.assertLessEqual(lc01_chars, 650_000)

        lc02 = by_id["lc02_needle_in_repo"]
        self.assertGreaterEqual(len(lc02["setup"]), 40)
        self.assertLess(len(lc02["setup"]), MAX_FILES)
        total_bytes = sum(len(v.encode("utf-8")) for v in lc02["setup"].values())
        self.assertGreaterEqual(total_bytes, 200_000)
        self.assertLess(total_bytes, MAX_TOTAL_BYTES)

        lc03 = by_id["lc03_compaction_memory"]
        self.assertEqual(len(lc03["turns"]), 6)
        self.assertGreaterEqual(sum(len(x) for x in lc03["turns"]), 250_000)


class IndependentGroundTruthTests(unittest.TestCase):
    def test_math_and_data_answers_independently_verified(self):
        by_id = {t["id"]: t for t in overnight_v2.TASKS}

        # v2_s06_grid_dp_mod: confirm > 0 and matches independent recursive memoization
        blocked = {(2, 3), (4, 4), (5, 7), (7, 2), (8, 9)}
        memo = {}

        def count(r, c, d, run):
            if r == 11 and c == 11:
                return 1
            k = (r, c, d, run)
            if k in memo:
                return memo[k]
            ans = 0
            if c + 1 < 12 and (r, c + 1) not in blocked:
                if d != "R":
                    ans += count(r, c + 1, "R", 1)
                elif run < 2:
                    ans += count(r, c + 1, "R", run + 1)
            if r + 1 < 12 and (r + 1, c) not in blocked:
                if d != "D":
                    ans += count(r + 1, c, "D", 1)
                elif run < 2:
                    ans += count(r + 1, c, "D", run + 1)
            memo[k] = ans
            return ans

        grid_ans = count(0, 1, "R", 1) + count(1, 0, "D", 1)
        self.assertEqual(by_id["v2_s06_grid_dp_mod"]["checks"][0]["all"], [str(grid_ans)])

        # v2_s07_diophantine_opt: verify candidate satisfies all constraints
        vals = [int(x) for x in by_id["v2_s07_diophantine_opt"]["checks"][0]["all"]]
        obj, x, y, z = vals
        self.assertEqual(3 * x + 5 * y + 2 * z, 117)
        self.assertGreaterEqual(x + 2 * y, 22)
        self.assertEqual((x + y) % 4, 1)
        self.assertGreater(z, y)
        self.assertEqual(7 * x + 4 * y + 9 * z, obj)

        # v2_s08_exact_prob: verify linear equations h = P_win
        p_str = by_id["v2_s08_exact_prob"]["checks"][0]["all"][0]
        h2 = Fraction(p_str)
        # Solve directly in terms of h2:
        # h1 = 3/5 * h2
        # h2 = 1/2 * h3 + 1/3 * h1 + 1/6 * h2 => 2/3 * h2 = 1/2 * h3 => h3 = 4/3 * h2? Wait:
        # 5/6 * h2 - 1/5 * h2 = 1/2 * h3 => 19/30 * h2 = 1/2 * h3 => h3 = 19/15 * h2
        h1 = Fraction(3, 5) * h2
        h3 = Fraction(19, 15) * h2
        h4 = Fraction(3, 4) + Fraction(1, 4) * h3
        self.assertEqual(h3, Fraction(2, 3) * h4 + Fraction(1, 3) * h2)
        self.assertEqual(h2, Fraction(1, 2) * h3 + Fraction(1, 3) * h1 + Fraction(1, 6) * h2)

        # v2_s09_log_forensics
        v = by_id["v2_s09_log_forensics"]["checks"][0]["value"]
        # e1:+108.00, e2:+50.00, e3:-27.50, e4:+64.00, e5:+80.50, e6:-10.50
        self.assertEqual(v, {"unique_events": 6, "malformed_lines": 2,
                             "USD": 70.0, "EUR": 80.5, "GBP": 114.0, "NET_USD": 264.5})

        # lc01_amendment_ledger: AO-1 (+6500 compute, -1200 cooling), AO-2 revoked, AO-3 (+2600 optical, 2026-10-28), AO-4 (+3100 storage)
        lc01 = by_id["lc01_amendment_ledger"]["checks"][0]["value"]
        self.assertEqual(lc01, {
            "compute_nodes": 48500, "storage_array": 21600, "optical_fabric": 12000,
            "cooling_loop": 14000, "commissioning": 7900, "total_usd": 104000, "delivery_date": "2026-10-28",
        })

        # lc03_compaction_memory: 3+2+1=6 errors, 1200 - 6*35 = 990 >= 950
        lc03 = by_id["lc03_compaction_memory"]["checks"][0]["value"]
        self.assertEqual(lc03, {
            "audit_tag": "AURORA-7", "incident_count": 3, "total_errors": 6, "net_score": 990, "bonus_eligible": 1
        })

    def test_buggy_setups_fail_and_fixed_pass_hidden_tests(self):
        by_id = {t["id"]: t for t in overnight_v2.TASKS}
        for tid in ("v2_s04_fix_multi_bug", "lc02_needle_in_repo"):
            task = by_id[tid]
            hidden = next(c for c in task["checks"] if c["type"] == "hidden_tests")
            with self.subTest(tid=tid), tempfile.TemporaryDirectory() as tmp:
                ws = Workspace(Path(tmp) / "w")
                for rel, body in task["setup"].items():
                    ws.write_text(rel, body)
                ws.write_text(hidden["file"], hidden["code"])
                bad = T.execute("run_tests", T.ToolContext(ws, max_seconds=60.0), {"path": hidden["file"]})
                self.assertFalse(bad.ok, f"{tid}: unpatched setup must fail hidden tests")
                if tid == "v2_s04_fix_multi_bug":
                    ws.write_text("ledger/money.py", (
                        "from decimal import Decimal, ROUND_HALF_EVEN\n\n"
                        "class Money:\n"
                        "    def __init__(self, amount, currency='USD'):\n"
                        "        self.amount = Decimal(str(amount))\n"
                        "        self.currency = currency\n"
                        "    def cents(self):\n"
                        "        return int((self.amount * 100).quantize(Decimal('1'), rounding=ROUND_HALF_EVEN))\n"
                        "    def add(self, other):\n"
                        "        if self.currency != other.currency:\n"
                        "            raise ValueError('currency mismatch')\n"
                        "        return Money(self.amount + other.amount, self.currency)\n"
                    ))
                    ws.write_text("ledger/engine.py", (
                        "import datetime as dt\nfrom .money import Money\n\n"
                        "class LedgerEngine:\n"
                        "    def __init__(self):\n"
                        "        self.records, self.seen = [], {}\n"
                        "    def post(self, tx_id, account, amount_str, currency, ts_utc):\n"
                        "        payload = (account, amount_str, currency, ts_utc)\n"
                        "        if tx_id in self.seen:\n"
                        "            if self.seen[tx_id] != payload:\n"
                        "                raise ValueError('idempotency conflict')\n"
                        "            return False\n"
                        "        m = Money(amount_str, currency)\n"
                        "        self.seen[tx_id] = payload\n"
                        "        self.records.append((tx_id, account, m, ts_utc))\n"
                        "        return True\n"
                        "    def daily_total_cents(self, account, day_date, currency='USD'):\n"
                        "        start = dt.datetime(day_date.year, day_date.month, day_date.day, tzinfo=dt.timezone.utc)\n"
                        "        end = start + dt.timedelta(days=1)\n"
                        "        return sum(m.cents() for _t, a, m, ts in self.records "
                        "if a == account and m.currency == currency and start <= ts < end)\n"
                    ))
                else:
                    ws.write_text("repo/config/defaults.py",
                                  ws.read_text("repo/config/defaults.py").replace("'0.12'", "'0.10'"))
                    ws.write_text("repo/pipeline/normalizer.py", (
                        "from decimal import Decimal, ROUND_HALF_UP\n\n"
                        "def normalize_line(item):\n"
                        "    qty = int(item['qty'])\n"
                        "    price = Decimal(str(item['unit_price'])).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)\n"
                        "    return {'sku': item['sku'].strip().upper(), 'qty': qty, 'unit_price': price}\n"
                    ))
                    ws.write_text("repo/pricing/tax_calc.py",
                                  ws.read_text("repo/pricing/tax_calc.py").replace(
                                      "subtotal * Decimal(CROSS_BORDER_RATE)",
                                      "(subtotal - threshold) * Decimal(CROSS_BORDER_RATE)"))
                    repro = T.execute("run_python", T.ToolContext(ws, max_seconds=30.0), {"path": "repro.py"})
                    self.assertTrue(repro.ok and "REPRO_OK" in repro.text, repro.text)
                good = T.execute("run_tests", T.ToolContext(ws, max_seconds=60.0), {"path": hidden["file"]})
                self.assertTrue(good.ok, good.text)


class GraderAndDryRunTests(unittest.TestCase):
    def test_json_equals_accepts_string_bool_and_numeric_fields_with_correct_types(self):
        expected = {"audit_tag": "AURORA-7", "date": "2026-12-09", "approved": True, "count": 1, "total": 3.25}
        check = {"type": "json_equals", "path": "ledger.json", "value": expected, "tol": 0.01}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for overrides, ok in (({"total": 3.255}, True), ({"audit_tag": "aurora-7"}, False),
                                  ({"date": 20261209}, False), ({"count": True}, False), ({"approved": 1}, False),
                                  ({"approved": False}, False), ({"total": 3.3}, False)):
                with self.subTest(overrides=overrides):
                    (work / "ledger.json").write_text(json.dumps({**expected, **overrides}))
                    self.assertEqual(ev.grade(check, work, "", [], work)["ok"], ok)

    def test_answer_has_normalizes_fullwidth_and_unicode_minus(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertTrue(ev.grade({"type": "answer_has", "all": ["55252"]}, p, "答案是 ５５，２５２ 个", [], p)["ok"])
            self.assertTrue(ev.grade({"type": "answer_has", "any": ["-1/9"]}, p, "结果：−１／９", [], p)["ok"])

    def test_from_answer_html_case_insensitive(self):
        html = "<!doctype html><html><body><button id='toggle-btn'>Go</button><button id='sound-btn'>S</button></body></html>"
        with tempfile.TemporaryDirectory() as tmp, FakeLlamaServer(
                respond=lambda _b: {"reasoning": "ok", "content": f"```HTML\n{html}\n```"}) as fake:
            out = Path(tmp) / "run_html"
            res = subprocess.run(
                [sys.executable, "-I", str(ROOT / "scripts/overnight_eval.py"),
                 "--tasks", str(ROOT / "eval/harness_tasks/overnight_v2.py"),
                 "--only", "u03_simple",
                 "--dry-run-url", fake.base_url,
                 "--out", str(out)],
                cwd=ROOT, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertTrue((out / "artifacts/u03_simple/from_answer.html").is_file())

    def test_team_size_observational_vs_graded(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            obs = ev.grade({"type": "team_size", "min": 1, "max": 4, "graded": False}, p, "", [], p)
            self.assertFalse(obs["ok"])
            self.assertFalse(obs["graded"])
            req = ev.grade({"type": "team_size", "min": 0, "max": 0, "graded": True}, p, "", ["a"], p)
            self.assertFalse(req["ok"])
            self.assertTrue(req["graded"])

    def test_storyboard_no_scrollbars_with_real_chrome(self):
        ok, why = bc.capture_status()
        if not ok:
            self.skipTest(f"sandboxed chrome capture unavailable: {why}")
        anim_fit = """<!doctype html><html><body style="margin:0;overflow:hidden;background:#0f172a">
<canvas id="c" width="800" height="450" style="display:block"></canvas>
<script>
const ctx = document.getElementById('c').getContext('2d');
let t = 0;
function loop(){ t += 0.06; ctx.fillStyle='#0f172a'; ctx.fillRect(0,0,800,450);
  ctx.fillStyle='#facc15'; ctx.beginPath(); ctx.arc(120 + (t*160)%560, 225, 48, 0, Math.PI*2); ctx.fill();
  requestAnimationFrame(loop); }
requestAnimationFrame(loop);
</script></body></html>"""
        anim_tall = anim_fit.replace("overflow:hidden;", "").replace("</body>", '<div style="height:1800px"></div></body>')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "fit.html").write_text(anim_fit, encoding="utf-8")
            (root / "tall.html").write_text(anim_tall, encoding="utf-8")
            res_fit = ev.storyboard(root / "fit.html", [0.4, 1.0], root / "sb_fit",
                                    width=800, height=450, no_scrollbars=True)
            self.assertTrue(res_fit["ok"], res_fit)
            self.assertTrue(res_fit["scrollbar_ok"])
            self.assertFalse(res_fit["layout"]["has_v_scroll"])
            res_tall = ev.storyboard(root / "tall.html", [0.4, 1.0], root / "sb_tall",
                                     width=800, height=450, no_scrollbars=True)
            self.assertFalse(res_tall["ok"], res_tall)
            self.assertFalse(res_tall["scrollbar_ok"])
            self.assertTrue(res_tall["layout"]["has_v_scroll"])

    def test_overnight_eval_dry_run_v2_simple_and_tuning(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlamaServer(
                respond=lambda _b: {"reasoning": "ok", "content": "Paris"}) as fake:
            out = Path(tmp) / "run_v2"
            res = subprocess.run(
                [sys.executable, "-I", str(ROOT / "scripts/overnight_eval.py"),
                 "--tasks", str(ROOT / "eval/harness_tasks/overnight_v2.py"),
                 "--only", "u03_simple",
                 "--dry-run-url", fake.base_url,
                 "--first-turn-effort", "high",
                 "--first-turn-reasoning-cap", "1024",
                 "--out", str(out)],
                cwd=ROOT, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["passed"], 1)
            self.assertEqual(summary["agent_tuning"],
                             {"first_turn_effort": "high", "first_turn_reasoning_cap": 1024})
            chat_reqs = [r["body"] for r in fake.requests if r["path"].startswith("/v1/chat")]
            self.assertEqual(chat_reqs[0]["chat_template_kwargs"]["reasoning_effort"], "high")


if __name__ == "__main__":
    unittest.main()
