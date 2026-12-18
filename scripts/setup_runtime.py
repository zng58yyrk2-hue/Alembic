"""Download the sandbox's Python runtime and libraries into runtime/ and sandbox_libs/ (both git-ignored).

Alembic runs model-written Python inside a macOS Seatbelt sandbox. It uses a standalone Python 3.12
(python-build-standalone) with numpy, scipy, sympy, networkx, z3, pandas, pillow and matplotlib, and keeps
sympy + mpmath for the older system-Python path. Run once after cloning, from the repository root:

    python3 -I scripts/setup_runtime.py

Re-running is safe: finished steps are skipped. Needs network access only for this step.
"""
import hashlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
PY_HOME = RUNTIME / "python3.12" / "python"
PY_BIN = PY_HOME / "bin" / "python3.12"
PY312_LIBS = RUNTIME / "sandbox_libs_py312"
SYSTEM_LIBS = ROOT / "sandbox_libs"

PY_RELEASE = "20261201"
PY_FILE = f"cpython-3.12.16+{PY_RELEASE}-aarch64-apple-darwin-install_only_stripped.tar.gz"
PY_URL = ("https://github.com/astral-sh/python-build-standalone/releases/download/"
          f"{PY_RELEASE}/{PY_FILE.replace('+', '%2B')}")
PY_SHA256 = "36a3944fac60849b70a557f7b3ae6bbe71ffd8776a903b836e9517067de83f65"

PY312_PACKAGES = [
    "numpy==2.5.5", "scipy==1.18.1", "sympy==1.14.0", "mpmath==1.3.0", "networkx==3.7", "z3-solver==5.5.0.0",
    "pandas==3.1.2", "pillow==13.0.0", "matplotlib==3.11.2",
]
SYSTEM_PACKAGES = ["sympy==1.14.0", "mpmath==1.3.0"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_python() -> None:
    if PY_BIN.is_file():
        print("Python 3.12 runtime: already installed")
        return
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / PY_FILE
        print(f"Downloading {PY_FILE} ...", flush=True)
        urllib.request.urlretrieve(PY_URL, archive)
        if sha256(archive) != PY_SHA256:
            sys.exit("SHA-256 mismatch for the Python download; nothing was installed.")
        target = RUNTIME / "python3.12"
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir(parents=True)
        with tarfile.open(archive) as tar:
            tar.extractall(target, filter="data")
    print("Python 3.12 runtime: installed")


def pip_target(python: str, target: Path, packages, extra=()) -> None:
    if target.is_dir() and any(target.iterdir()):
        print(f"{target.relative_to(ROOT)}: already installed")
        return
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-compile",
                    "--only-binary=:all:", "--target", str(target), *extra, *packages], check=True)
    print(f"{target.relative_to(ROOT)}: installed")


def main() -> int:
    if sys.platform != "darwin":
        sys.exit("Alembic's sandbox needs macOS (Seatbelt).")
    install_python()
    pip_target(str(PY_BIN), PY312_LIBS, PY312_PACKAGES)
    # Pure-Python libraries for the system /usr/bin/python3 path; any recent pip can fetch these.
    pip_target(str(PY_BIN), SYSTEM_LIBS, SYSTEM_PACKAGES)
    print("Done. Run the tests with: python3 -I scripts/run_all_tests.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
