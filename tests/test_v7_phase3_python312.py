"""Phase 3-4: the downloaded Python 3.12 + scientific libraries inside the same offline sandbox.
Skipped when runtime/ is not installed (it is git-ignored and downloaded per machine)."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness import tools as T  # noqa: E402
from src.harness.workspace import Workspace  # noqa: E402
from src.verifiers import sandbox as S  # noqa: E402

AVAILABLE = S.modern_python_available()


class ProfileTests(unittest.TestCase):
    def test_default_profiles_do_not_mention_the_new_runtime(self):
        plain = S.build_deny_default_profile("/private/tmp/x", extra_read_dirs=["/private/tmp"])
        self.assertNotIn("python3.12", plain)
        self.assertEqual(plain, S.build_deny_default_profile("/private/tmp/x", extra_read_dirs=["/private/tmp"],
                                                             python_home=None))
        modern = S.build_deny_default_profile("/private/tmp/x", python_home="/opt/py")
        self.assertIn('(literal "/opt/py/bin/python3.12")', modern)
        self.assertIn('(subpath "/opt/py")', modern)
        for rule in ("(deny network*)", '(deny mach-lookup (global-name-regex #"^.*$"))', "(deny default)"):
            self.assertIn(rule, modern)

    def test_unknown_runtime_is_rejected(self):
        with self.assertRaises(ValueError):
            S.run_python_sandboxed("print(1)", runtime="python4")


@unittest.skipUnless(AVAILABLE, "Python 3.12 runtime not installed")
class ModernPythonTests(unittest.TestCase):
    def run_py(self, code, **kw):
        return S.run_python_sandboxed(code, runtime="py312", timeout_s=kw.pop("timeout_s", 30), **kw)

    def test_modern_syntax_and_scientific_libraries(self):
        res = self.run_py(
            "import sys, numpy as np, scipy.optimize as so, sympy, networkx as nx, z3, pandas as pd, PIL\n"
            "print(sys.version_info[:2] == (3, 12), (255).bit_count())\n"
            "match [1, 2]:\n    case [a, b]: print('match', a + b)\n"
            "print(np.linalg.solve([[2, 1], [1, 3]], [3, 5]).round(3).tolist())\n"
            "print(round(so.brentq(lambda x: x * x - 2, 0, 2), 6), sympy.factor(sympy.Symbol('x')**2 - 1))\n"
            "x = z3.Int('x'); s = z3.Solver(); s.add(x * x == 49, x > 0); s.check(); print(s.model()[x])\n"
            "print(nx.shortest_path_length(nx.path_graph(5), 0, 4), pd.Series([1, 2, 3]).sum())\n"
            "import matplotlib.pyplot as plt; plt.plot([1, 2]); plt.savefig('p.png')\n"
            "import os; print(os.path.getsize('p.png') > 1000)\n")
        self.assertTrue(res.ok, res.stderr)
        self.assertEqual(res.stdout.split(), ["True", "8", "match", "3", "[0.8,", "1.4]", "1.414214", "(x", "-",
                                              "1)*(x", "+", "1)", "7", "4", "6", "True"])

    def test_same_walls_as_before(self):
        with tempfile.NamedTemporaryFile(dir=ROOT, prefix="sentinel_", suffix=".txt") as sentinel:
            sentinel.write(b"secret")
            sentinel.flush()
            probes = {
                "network": "import socket; socket.create_connection(('1.1.1.1', 443), timeout=3)",
                "read under /Users": f"print(open({sentinel.name!r}).read())",
                "write into the libraries": f"open({str(S.PY312_LIBS_DIR / 'evil.py')!r}, 'w').write('x')",
                "write into the interpreter": f"open({str(S.PY312_HOME / 'evil.txt')!r}, 'w').write('x')",
                "start a program": "import subprocess; subprocess.run(['/bin/ls'])",
                "fork": "import os; os.fork()",
            }
            for name, code in probes.items():
                res = self.run_py(code)
                self.assertFalse(res.ok, f"{name} must be refused: {res.stdout}")
                self.assertNotIn("secret", res.stdout)
        self.assertFalse((S.PY312_LIBS_DIR / "evil.py").exists())

    def test_old_engine_still_uses_system_python(self):
        res = S.run_python_sandboxed("import sys; print(sys.version_info[:2])")
        self.assertTrue(res.ok)
        self.assertEqual(res.stdout.strip(), "(3, 9)")

    def test_harness_tools_use_the_modern_runtime(self):
        self.assertEqual(T.PY_RUNTIME, "py312")
        self.assertIn("numpy", T.TOOLS["run_python"].description)
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp) / "files")
            res = T.execute("run_python", T.ToolContext(ws), {"code": "import numpy, sys; print(sys.version_info[:2])"})
            self.assertTrue(res.ok, res.text)
            self.assertIn("(3, 12)", res.text)

    def test_runtime_files_match_what_was_installed(self):
        record = next(S.PY312_LIBS_DIR.glob("numpy-*.dist-info")) / "RECORD"
        line = next(l for l in record.read_text().splitlines() if l.startswith("numpy/__init__.py,"))
        expected = line.split(",")[1].split("=", 1)[1]
        actual = hashlib.sha256((S.PY312_LIBS_DIR / "numpy/__init__.py").read_bytes()).digest()
        import base64
        self.assertEqual(base64.urlsafe_b64encode(actual).rstrip(b"=").decode(), expected)


if __name__ == "__main__":
    unittest.main()
