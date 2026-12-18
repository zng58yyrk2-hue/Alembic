"""Run every offline test suite (tests/test_*.py) on this Python, one process each; exit 1 if any fails.

    python3 -I scripts/run_all_tests.py            # all suites
    python3 -I scripts/run_all_tests.py --repeat 5 phase2_core   # stress one suite for flakiness
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("filters", nargs="*", help="only suites whose file name contains one of these")
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    suites = sorted(p for p in (ROOT / "tests").glob("test_*.py")
                    if not args.filters or any(f in p.name for f in args.filters))
    failed = []
    for suite in suites:
        for attempt in range(args.repeat):
            t0 = time.monotonic()
            res = subprocess.run([sys.executable, str(suite)], cwd=ROOT, capture_output=True, text=True, timeout=1800)
            tail = (res.stdout + res.stderr).strip().splitlines()[-1:] or [""]
            ok = res.returncode == 0
            print(f"{'ok  ' if ok else 'FAIL'} {suite.name}{f' #{attempt + 1}' if args.repeat > 1 else ''} "
                  f"({time.monotonic() - t0:.1f}s) {tail[0][:100]}", flush=True)
            if not ok:
                failed.append(suite.name)
                print((res.stdout + res.stderr)[-3000:], flush=True)
                break
    print(f"\n{len(suites) - len(set(failed))}/{len(suites)} suites passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
