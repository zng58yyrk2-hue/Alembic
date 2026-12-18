"""Overnight real-model task set v1 (2026-12-08): Phase 1 solo tasks (1-5), Phase 2 team tasks (2-8), the pelican.

Self-written public tasks only; nothing here comes from or touches the sealed sets. Each task:
  id, phase, mode (solo | ultra), turns (one user message per turn, same session), setup (files placed in
  the task folder before the first turn), checks (graded by the host afterwards, never shown to the model),
  deadline_s (per turn), tags.
Check types:
  hidden_tests  {file, code}: a unittest file copied next to the agent's files in a scratch copy and run in
                the sandbox; passes only if every test passes.
  answer_has    {all: [...], any: [...]}: case-insensitive substrings of the final answer of the last turn.
  file_has      {path, all: [...], regex_all: [...]}: content checks on a produced file.
  run_output    {path, expect}: run a produced script in the sandbox; stdout must contain expect.
  json_equals   {path, value, tol}: a produced JSON file equals value (floats within tol).
  web           {path, animated, svg, required_ids}: the offline structural web checker.
  team_size     {min, max}: number of sub-agents the coordinator started (ultra only).
  storyboard    {path_glob, times}: real sandboxed screenshots saved for the user (not graded, pixels noted).
"""

SOLO_DEADLINE = 1800.0

T_PRIMES = '''
import unittest
from primes import is_prime, primes_up_to
class T(unittest.TestCase):
    def test_small(self):
        self.assertEqual([n for n in range(-3, 30) if is_prime(n)], [2, 3, 5, 7, 11, 13, 17, 19, 23, 29])
    def test_big(self):
        self.assertTrue(is_prime(1_000_000_007)); self.assertFalse(is_prime(1_000_000_007 * 3))
    def test_upto(self):
        self.assertEqual(primes_up_to(1), []); self.assertEqual(len(primes_up_to(100000)), 9592)
        self.assertEqual(primes_up_to(13)[-1], 13)
'''

STATS_BUGGY = '''def mean(xs):
    return sum(xs) / len(xs)


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def mode(xs):
    """Most common value; on a tie, the smallest of the tied values."""
    counts = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1
    return max(counts, key=counts.get)
'''
STATS_VISIBLE = '''import unittest
from stats import mean, median, mode
class TestStats(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([1, 2, 3, 4]), 2.5)
    def test_median_odd(self):
        self.assertEqual(median([3, 1, 2]), 2)
    def test_median_even(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)
    def test_mode_tie(self):
        self.assertEqual(mode([3, 3, 1, 1, 2]), 1)
'''
T_STATS = '''
import unittest
from stats import mean, median, mode
class T(unittest.TestCase):
    def test_all(self):
        self.assertEqual(median([10, 2]), 6); self.assertEqual(median([5]), 5)
        self.assertEqual(mode([7, 9, 9, 7, 8, 8]), 7); self.assertEqual(mode([4]), 4)
        self.assertEqual(median([1, 2, 3, 4, 5, 6]), 3.5)
    def test_empty(self):
        for f in (mean, median, mode):
            with self.assertRaises(ValueError):
                f([])
'''

T_ROMAN = '''
import unittest
from roman import to_roman, from_roman
class T(unittest.TestCase):
    def test_round(self):
        for n in range(1, 4000):
            self.assertEqual(from_roman(to_roman(n)), n)
    def test_known(self):
        self.assertEqual(to_roman(1994), "MCMXCIV"); self.assertEqual(to_roman(3999), "MMMCMXCIX")
        self.assertEqual(from_roman("XLII"), 42)
    def test_bad(self):
        for bad in ("IIII", "VV", "IC", "", "ABC"):
            with self.assertRaises(ValueError):
                from_roman(bad)
        for n in (0, 4000, -5):
            with self.assertRaises(ValueError):
                to_roman(n)
'''

SALES_CSV = """date,region,product,units,unit_price
2026-01-03,North,Widget,10,2.50
2026-01-04,South,Gadget,3,19.99
2026-01-04,North,Gadget,1,19.99
2026-01-05,East,Widget,7,2.50
2026-01-06,South,Widget,12,2.50
2026-01-06,East,Gizmo,2,105.00
2026-01-07,North,Gizmo,1,105.00
2026-01-08,South,Gadget,5,19.99
2026-01-09,East,Widget,4,2.50
2026-01-10,North,Widget,6,2.50
"""

T_DET = '''
import unittest
from fractions import Fraction
from matrix import det
class T(unittest.TestCase):
    def test_det(self):
        self.assertEqual(det([[2]]), 2)
        self.assertEqual(det([[1, 2], [3, 4]]), -2)
        self.assertEqual(det([[0, 1, 2], [1, 0, 3], [4, -3, 8]]), -2)
        self.assertEqual(det([[Fraction(1, 2), 1], [1, 2]]), 0)
        self.assertEqual(det([[0, 0, 1], [0, 1, 0], [1, 0, 0]]), -1)
        h = [[Fraction(1, i + j + 1) for j in range(6)] for i in range(6)]
        self.assertEqual(det(h), Fraction(1, 186313420339200000))
    def test_bad(self):
        with self.assertRaises(ValueError):
            det([[1, 2, 3], [4, 5, 6]])
'''

TEXT = ("The river ran past the old mill. The miller watched the river and the river watched the sky. "
        "Sky and river, mill and miller: the mill turned while the river ran. A heron stood in the river. "
        "The heron, the miller and the sky were quiet; only the river and the mill made noise.\n")

T_LIS = '''
import unittest, random, time
from lis import longest_increasing_subsequence as lis
def ok(seq, sub):
    it = iter(seq)
    return all(any(x == y for y in it) for x in sub) and all(a < b for a, b in zip(sub, sub[1:]))
class T(unittest.TestCase):
    def test_small(self):
        self.assertEqual(lis([]), [])
        r = lis([10, 9, 2, 5, 3, 7, 101, 18]); self.assertEqual(len(r), 4); self.assertTrue(ok([10, 9, 2, 5, 3, 7, 101, 18], r))
        self.assertEqual(len(lis([5, 5, 5])), 1)
    def test_big(self):
        rng = random.Random(3); seq = [rng.randrange(10**6) for _ in range(200000)]
        t = time.time(); r = lis(seq); self.assertLess(time.time() - t, 5.0)
        self.assertTrue(ok(seq, r)); self.assertGreater(len(r), 800)
'''

SHAPES = '''import math


class Rectangle:
    def __init__(self, w, h):
        if w <= 0 or h <= 0:
            raise ValueError("sides must be positive")
        self.w, self.h = w, h

    def area(self):
        return self.w * self.h

    def perimeter(self):
        return 2 * (self.w + self.h)


class Circle:
    def __init__(self, r):
        if r <= 0:
            raise ValueError("radius must be positive")
        self.r = r

    def area(self):
        return math.pi * self.r ** 2

    def perimeter(self):
        return 2 * math.pi * self.r
'''
SHAPES_TEST = '''import unittest, math
from shapes import Rectangle, Circle
class TestShapes(unittest.TestCase):
    def test_rect(self):
        self.assertEqual(Rectangle(3, 4).area(), 12)
    def test_circle(self):
        self.assertAlmostEqual(Circle(1).perimeter(), 2 * math.pi)
'''
T_SHAPES = '''
import unittest
from shapes import Rectangle, Circle, Triangle, total_area
class T(unittest.TestCase):
    def test_triangle(self):
        self.assertAlmostEqual(Triangle(3, 4, 5).area(), 6.0)
        self.assertEqual(Triangle(3, 4, 5).perimeter(), 12)
        for bad in ((1, 2, 3), (1, 1, 5), (0, 1, 1), (-3, 4, 5)):
            with self.assertRaises(ValueError):
                Triangle(*bad)
    def test_total(self):
        self.assertAlmostEqual(total_area([Rectangle(1, 2), Triangle(3, 4, 5)]), 8.0)
        self.assertEqual(total_area([]), 0)
'''

T_BDAYS = '''
import unittest, datetime as d
from bdays import business_days
class T(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(business_days(d.date(2026, 12, 7), d.date(2026, 12, 13)), 5)
        self.assertEqual(business_days(d.date(2026, 12, 12), d.date(2026, 12, 13)), 0)
        self.assertEqual(business_days(d.date(2026, 12, 7), d.date(2026, 12, 7)), 1)
    def test_holidays(self):
        self.assertEqual(business_days(d.date(2026, 12, 21), d.date(2027, 1, 3),
                                       holidays=[d.date(2026, 12, 25), d.date(2027, 1, 1), d.date(2026, 12, 27)]), 8)
    def test_reversed(self):
        with self.assertRaises(ValueError):
            business_days(d.date(2026, 12, 9), d.date(2026, 12, 1))
'''

T_RLE = '''
import unittest, random
from rle import encode, decode
class T(unittest.TestCase):
    def test_known(self):
        self.assertEqual(encode("aaabccdddd"), "3a1b2c4d"); self.assertEqual(encode(""), "")
        self.assertEqual(decode("12x1y"), "x" * 12 + "y")
    def test_round(self):
        rng = random.Random(1)
        for _ in range(300):
            s = "".join(rng.choice("ab c\\n!") * rng.randrange(1, 15) for _ in range(rng.randrange(0, 8)))
            self.assertEqual(decode(encode(s)), s)
    def test_bad(self):
        for bad in ("3", "a", "0a", "2"):
            with self.assertRaises(ValueError):
                decode(bad)
'''

PROJECT_FILES = {
    "proj/api/routes.py": "from proj.core import billing\n\nROUTES = {'/invoice': billing.make_invoice}\n",
    "proj/core/billing.py": ("def make_invoice(order):\n    return {'id': order['id'], 'total': order['qty'] * order['price']}\n\n"
                             "def _apply_discount(total, code):\n    return total * 0.9 if code == 'WINTER' else total\n"),
    "proj/core/refunds.py": ("def handle_refund(request):\n    \"\"\"Refund handler.\"\"\"\n    if request.get('reason') == 'damaged':\n"
                             "        return 'REFUND-FULL-7731'\n    return 'REFUND-STORE-CREDIT'\n"),
    "proj/core/__init__.py": "",
    "proj/util/strings.py": "def slug(s):\n    return '-'.join(s.lower().split())\n",
    "proj/util/dates.py": "import datetime\n\ndef today():\n    return datetime.date.today().isoformat()\n",
    "proj/README.md": "# Shop backend\nSmall service: invoices, refunds, helpers.\n",
}

T_VALID = '''
import unittest
from validate import validate
S = {"type": "object", "required": ["name", "tags"], "properties": {
    "name": {"type": "string"}, "age": {"type": "integer"},
    "tags": {"type": "array", "items": {"type": "string"}},
    "home": {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}}}
class T(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(validate({"name": "a", "tags": []}, S), [])
        self.assertEqual(validate({"name": "a", "tags": ["x"], "age": 3, "home": {"city": "Oslo"}}, S), [])
    def test_errors(self):
        e = validate({"tags": [1]}, S); self.assertEqual(len(e), 2)
        self.assertTrue(any("name" in x for x in e)); self.assertTrue(any("tags[0]" in x or "tags/0" in x or "tags.0" in x for x in e))
        self.assertTrue(validate({"name": "a", "tags": [], "age": True}, S), "bool is not an integer")
        self.assertTrue(validate({"name": "a", "tags": [], "home": {}}, S))
        self.assertTrue(validate([], S))
'''

APP_BUGGY = '''import json

DATA = '{"items": [{"name": "a", "qty": "4", "price": 3}, {"name": "b", "qty": 5, "price": 6}]}'


def total(items):
    t = 0
    for it in items:
        t += it["qty"] * it["price"]
    return t


if __name__ == "__main__":
    items = json.loads(DATA)["item"]
    print("TOTAL=" + total(items))
'''

INVENTORY_HIDDEN = '''
import unittest, io, os, tempfile, csv, contextlib
from inventory.models import Item
from inventory.store import Store, OutOfStock, UnknownItem
from inventory.report import export_csv, low_stock
from inventory import cli
class T(unittest.TestCase):
    def setUp(self):
        self.s = Store()
        self.s.add(Item("A1", "Bolt", 0.10, 500)); self.s.add(Item("B2", "Nut", 0.05, 8))
    def test_store(self):
        self.s.remove("A1", 100); self.assertEqual(self.s.get("A1").quantity, 400)
        with self.assertRaises(OutOfStock): self.s.remove("B2", 9)
        with self.assertRaises(UnknownItem): self.s.get("ZZ")
        self.s.add(Item("A1", "Bolt", 0.10, 5)); self.assertEqual(self.s.get("A1").quantity, 405)
        self.assertAlmostEqual(self.s.total_value(), 405 * 0.10 + 8 * 0.05)
    def test_report(self):
        self.assertEqual([i.sku for i in low_stock(self.s, 10)], ["B2"])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "o.csv"); export_csv(self.s, p)
            rows = list(csv.DictReader(open(p)))
            self.assertEqual([r["sku"] for r in rows], ["A1", "B2"]); self.assertEqual(rows[1]["quantity"], "8")
    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            db = os.path.join(d, "db.json")
            self.assertEqual(cli.main(["--db", db, "add", "C3", "Washer", "0.02", "50"]), 0)
            self.assertEqual(cli.main(["--db", db, "remove", "C3", "60"]), 1)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["--db", db, "low", "100"]), 0)
            self.assertIn("C3", out.getvalue())
'''

PELICAN = """Create a complete, self-contained single-file HTML document (no external URLs, CDNs, images, or audio files) featuring a continuous one-take 2D animated SVG/Canvas scene (viewBox/aspect 16:9, responsive inside a 450px-tall frame without scrollbars) of a white pelican riding a modern bicycle across 5 distinct art eras in sequence:

1. Egyptian Tomb Mural (flat warm ochre/turquoise palette, profile stylized lines, hieroglyphic border)
2. Song Dynasty Ink Wash Landscape (rice paper, misty monochrome mountains, calligraphic brush strokes)
3. Japanese Ukiyo-e Woodblock Print (bold outlines, flat woodblock colors, stylized curling ocean waves)
4. Van Gogh Starry Night (swirling impasto brushstrokes, glowing rotating stars and crescent moon)
5. 8-bit Pixel Art Game (crisp blocky pixel style, floating coins, retro HUD score counter)

Requirements:
- Continuous one-take motion driven purely by simulation time `t` (20 seconds loop, 4 seconds per era): a single shared parametric skeleton drives wheel rotation, crank/pedal phase, two-bone IK pedaling legs, and pelican body bobbing continuously across era frames without stopping, jumping, or wheel reversal.
- Visible vertical frame wipe/portal transition every 4 seconds as the bicycle rides cleanly from one era into the next.
- Real-time synthesized Web Audio API music (zero external audio files): one continuous original melody across all 20 seconds that smoothly changes synthesized timbre per era (e.g., plucked harp/oud, pentatonic guqin pluck, koto/shamisen, lush swirling synth pad, 8-bit square-wave chiptune) plus a synthesized bicycle bell chime aligned with each era frame crossing.
- Include clean Play/Pause (`id="toggle-btn"`) and Sound On/Off (`id="sound-btn"`) buttons, plus a subtle era title badge showing the current era (1/5 to 5/5).
- Animate smoothly via `requestAnimationFrame`. Output ONLY one complete ```html ... ``` block."""


def _t(tid, prompt, checks, *, setup=None, turns=None, tags=(), mode="solo", phase="1-5", deadline=SOLO_DEADLINE):
    return {"id": tid, "phase": phase, "mode": mode, "turns": turns or [prompt], "setup": setup or {},
            "checks": checks, "deadline_s": deadline, "tags": list(tags)}


TASKS = [
    _t("s01_primes", "Write primes.py with is_prime(n) (correct for any int, including negatives and large values "
       "like 1_000_000_007, fast) and primes_up_to(n) returning a sorted list of all primes <= n (a sieve; n can be "
       "100000). Add your own unittest file and make sure it passes.",
       [{"type": "hidden_tests", "file": "hidden_primes.py", "code": T_PRIMES}], tags=["code"]),
    _t("s02_fix_stats", "stats.py has bugs and test_stats.py fails. Fix stats.py so all its tests pass. Also make "
       "mean, median and mode raise ValueError on an empty list. Don't change the tests.",
       [{"type": "hidden_tests", "file": "hidden_stats.py", "code": T_STATS}],
       setup={"stats.py": STATS_BUGGY, "test_stats.py": STATS_VISIBLE}, tags=["debug"]),
    _t("s03_roman", "Write roman.py with to_roman(n) for 1..3999 and from_roman(s) that accepts only canonical "
       "numerals (reject things like 'IIII', 'VV', 'IC', empty or non-roman text with ValueError; to_roman raises "
       "ValueError outside 1..3999). Test it.",
       [{"type": "hidden_tests", "file": "hidden_roman.py", "code": T_ROMAN}], tags=["code"]),
    _t("s04_sales_report", "sales.csv has sales rows. Compute revenue (units * unit_price) per region and write "
       "report.json as an object {region: revenue rounded to 2 decimals} plus a key \"TOTAL\". Verify the numbers "
       "by running code.",
       [{"type": "json_equals", "path": "report.json", "tol": 0.006,
         "value": {"North": 164.99, "South": 189.92, "East": 237.5, "TOTAL": 592.41}}],
       setup={"sales.csv": SALES_CSV}, tags=["data"]),
    _t("s05_digit_sum", "How many integers n with 1 <= n <= 1,000,000 have a digit sum of exactly 27? Compute it "
       "exactly (check with code) and state the final number clearly.",
       [{"type": "answer_has", "all": ["55252"]}], tags=["math"]),
    _t("s06_determinant", "Write matrix.py with det(m): exact determinant of a square matrix given as a list of "
       "lists of ints or fractions.Fraction (use exact arithmetic, return an int or Fraction; must work for 6x6 "
       "Hilbert matrices). Raise ValueError for non-square input. Test it.",
       [{"type": "hidden_tests", "file": "hidden_det.py", "code": T_DET}], tags=["code", "math"]),
    _t("s07_word_freq", "Count word frequencies in text.txt (case-insensitive, words are runs of letters). Write "
       "top5.txt with the 5 most frequent words, one per line as 'word count', most frequent first, ties broken "
       "alphabetically.",
       [{"type": "file_has", "path": "top5.txt", "all": ["the 14", "river 7", "and 5", "mill 4", "miller 3"], "regex_none": [r"(?m)^sky"]}],
       setup={"text.txt": TEXT}, tags=["data"]),
    _t("s08_counter_page", "Make counter.html: a single self-contained page with a number display (id=\"count\", "
       "starts at 0) and three buttons: id=\"inc\" (+1), id=\"dec\" (-1, never below 0) and id=\"reset\". No "
       "external resources. Check it.",
       [{"type": "web", "path": "counter.html", "required_ids": ["count", "inc", "dec", "reset"]}], tags=["web"]),
    _t("s09_orbit_svg", "Make orbit.html: a self-contained animated SVG of a small planet orbiting a glowing sun "
       "with a moon orbiting the planet, driven by requestAnimationFrame. No external resources. Check that it "
       "really moves.",
       [{"type": "web", "path": "orbit.html", "animated": True, "svg": True},
        {"type": "storyboard", "path": "orbit.html", "times": [0.5, 1.5, 2.5, 3.5]}], tags=["web", "anim"]),
    _t("s10_lis", "Write lis.py with longest_increasing_subsequence(seq) returning one longest strictly "
       "increasing subsequence (the elements, in order). It must handle 200,000 numbers in well under 5 seconds. "
       "Test it, including a timing test.",
       [{"type": "hidden_tests", "file": "hidden_lis.py", "code": T_LIS}], tags=["code"]),
    _t("s11_shapes_extend", "Extend shapes.py: add Triangle(a, b, c) with area() (Heron's formula) and "
       "perimeter(), raising ValueError for non-positive sides or impossible (including degenerate) triangles, and "
       "a function total_area(shapes). Keep the existing tests in test_shapes.py passing and add tests for the new "
       "code.",
       [{"type": "hidden_tests", "file": "hidden_shapes.py", "code": T_SHAPES}],
       setup={"shapes.py": SHAPES, "test_shapes.py": SHAPES_TEST}, tags=["code"]),
    _t("s12_business_days", "Write bdays.py with business_days(start, end, holidays=()) counting Monday-Friday "
       "dates from start to end inclusive (datetime.date), skipping dates in holidays; raise ValueError if end < "
       "start. Test it.",
       [{"type": "hidden_tests", "file": "hidden_bdays.py", "code": T_BDAYS}], tags=["code"]),
    _t("s13_rle", "Write rle.py with encode(s) / decode(s) for run-length encoding where each run is written as "
       "count then character (\"aaab\" -> \"3a1b\"; counts can be more than one digit; any character except digits "
       "may appear in the input). decode must raise ValueError on malformed input (missing count, missing "
       "character, zero count). Test round trips.",
       [{"type": "hidden_tests", "file": "hidden_rle.py", "code": T_RLE}], tags=["code"]),
    _t("s14_find_in_project", "The folder proj/ is a small codebase. Which file defines the function that handles "
       "refunds, and exactly what does it return for a damaged item? Look it up in the files; don't guess.",
       [{"type": "answer_has", "all": ["refunds.py", "REFUND-FULL-7731"]}], setup=PROJECT_FILES, tags=["search"]),
    _t("s15_json_validator", "Write validate.py with validate(data, schema) -> list of error strings (empty when "
       "valid) for this JSON-schema subset: type (object, array, string, integer, number, boolean; note that "
       "Python bool is not an integer), required, properties, items, nested to any depth. Each error message must "
       "include the path to the bad value, like 'tags[0]'. Test it.",
       [{"type": "hidden_tests", "file": "hidden_valid.py", "code": T_VALID}], tags=["code"]),
    _t("s16_integral", "Compute the exact value of the integral from 0 to 1 of x^2 * ln(x) dx. Verify it with "
       "sympy or numerically, then state the exact value as a fraction.",
       [{"type": "answer_has", "any": ["-1/9", "−1/9", "-\\frac{1}{9}", "- 1/9"]}], tags=["math"]),
    _t("s17_send_more", "Solve the cryptarithm SEND + MORE = MONEY (distinct digits, no leading zeros). Find the "
       "solution with code and give the full sum.",
       [{"type": "answer_has", "all": ["9567", "1085", "10652"]}], tags=["math", "search"]),
    _t("s18_memory_conventions", "", [
        {"type": "file_has", "path": "utils.py", "regex_all": [r"def qx_\w+", r"(?m)^  \S"],
         "regex_none": [r"(?m)^def (?!qx_)\w+", r"(?m)^(?:def|class) .*:[ \t]*\n    \S"]},  # first body level must be 2 spaces (4 = level two, allowed)
        {"type": "hidden_tests_glob", "pattern": "test*.py"}],
       turns=["House rules for this whole conversation: every function name you write must start with the prefix "
              "qx_, and Python files use 2-space indentation (not 4). Just confirm the rules in one sentence.",
              "Write utils.py with a function that reverses the order of words in a sentence, plus a unittest file "
              "test_utils.py, and run the tests.",
              "Add a function to utils.py that counts vowels in a string, add tests for it, and run all tests."],
       tags=["memory"]),
    _t("s19_memory_facts", "", [{"type": "answer_has", "all": ["4730|4,730|4 730", "14"],
                                 "any": ["337.86", "337.857", "337.9"]}],
       turns=["Some context for later: the client's budget is 4,730 euros and the hard deadline is March 14. "
              "Acknowledge in one sentence.",
              "Unrelated small job: write slugify.py with slugify(text) that lowercases, keeps letters/digits, and "
              "joins words with '-'. Test it.",
              "Now remind me of the client's budget and deadline, and compute the budget per day if the work runs "
              "from March 1 to the deadline inclusive (show 2 decimals)."],
       tags=["memory"]),
    _t("s20_traceback", "Running app.py crashes. Fix it so `python app.py` prints exactly TOTAL=42. Run it to "
       "confirm.",
       [{"type": "run_output", "path": "app.py", "expect": "TOTAL=42"}], setup={"app.py": APP_BUGGY}, tags=["debug"]),

    # ---------------------------------------------------------------- Phase 2-8: team tasks
    _t("u01_inventory", "Build a small Python package `inventory/` (with __init__.py) in 4 modules, each with its "
       "own unittest file under tests/ that passes:\n"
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
        {"type": "team_size", "min": 1, "max": 4}],
       mode="ultra", phase="2-8", deadline=5400.0, tags=["team", "code"]),
    _t("u02_four_seasons", "Make seasons.html: one self-contained page (no external resources) with an animated "
       "SVG story in 4 scenes that play in a 16-second loop, 4 seconds each: spring (blossoming tree), summer "
       "(bright sun over a lake), autumn (falling leaves), winter (snowfall over a cabin). Scenes cross-fade; a "
       "caption element id=\"scene-title\" shows the current season; a button id=\"toggle\" pauses and resumes. "
       "Drive everything with requestAnimationFrame. Check it visually.",
       [{"type": "web", "path": "seasons.html", "animated": True, "svg": True, "required_ids": ["scene-title", "toggle"]},
        {"type": "storyboard", "path": "seasons.html", "times": [1.0, 5.0, 9.0, 13.0]}],
       mode="ultra", phase="2-8", deadline=5400.0, tags=["team", "web", "anim"]),
    _t("u03_simple", "What is the capital of France? One word.",
       [{"type": "answer_has", "any": ["Paris", "巴黎"]}, {"type": "team_size", "min": 0, "max": 0}],
       mode="ultra", phase="2-8", deadline=1800.0, tags=["team", "simple"]),

    # ---------------------------------------------------------------- the pelican (user's extra test)
    _t("p01_pelican", PELICAN,
       [{"type": "web", "path": "*.html", "animated": True, "required_ids": ["toggle-btn", "sound-btn"]},
        {"type": "file_has", "path": "*.html", "all": ["requestAnimationFrame", "AudioContext"],
         "regex_all": [r"OscillatorNode|createOscillator"]},
        {"type": "storyboard", "path": "*.html", "times": [1.0, 3.9, 5.0, 9.0, 13.0, 17.0]}],
       mode="ultra", phase="extra", deadline=9000.0, tags=["team", "web", "anim", "audio"]),
]
