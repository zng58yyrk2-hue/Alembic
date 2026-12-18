"""Hardened deny-default macOS Seatbelt (sandbox-exec) runner with streaming byte caps,
process-group kill, fail-closed rlimits, and stdin secret/test isolation."""
from __future__ import annotations

import errno
import os
import re
import select
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

DEFAULT_MAX_STDIN_BYTES = 2 * 1024 * 1024  # 2 MiB hard cap on stdin payload
SANDBOX_LIBS_DIR = Path(__file__).resolve().parents[2] / "sandbox_libs"
# Phase 3-4: an optional modern interpreter + scientific libraries, downloaded into the project (git-ignored).
# Only callers that ask for runtime="py312" use them; every older path keeps /usr/bin/python3 3.9 unchanged.
PY312_HOME = Path(__file__).resolve().parents[2] / "runtime" / "python3.12" / "python"
PY312_BIN = PY312_HOME / "bin" / "python3.12"
PY312_LIBS_DIR = Path(__file__).resolve().parents[2] / "runtime" / "sandbox_libs_py312"
_NODE_PATHS = ("/opt/homebrew/bin/node", "/usr/local/bin/node")


@dataclass
class SandboxResult:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    output_exceeded: bool = False
    cancelled: bool = False

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "output_exceeded": self.output_exceeded,
            "cancelled": self.cancelled,
        }


def build_deny_default_profile(real_tmp_dir: str, *, extra_read_dirs: Optional[list] = None,
                               node_executable: Optional[str] = None,
                               browser_executable: Optional[str] = None,
                               python_home: Optional[str] = None) -> str:
    """Strict deny-default Seatbelt profile:
    - ZERO network access
    - ZERO Mach IPC lookup
    - ZERO process-fork (blocks fork bombs & rogue child spawning)
    - ZERO access to user home (/Users/*) or shared /tmp; symlink escapes are kernel-blocked
    - Read/write ONLY inside the dedicated ephemeral real_tmp_dir
    - Optional strictly READ-ONLY subpaths (e.g., isolated pure-Python sandbox_libs)
    """
    extra_reads = ""
    if extra_read_dirs:
        extra_reads = "\n".join(f'    (subpath "{os.path.realpath(str(d))}")' for d in extra_read_dirs)
        extra_reads = "\n" + extra_reads
    node_exec = ""
    if node_executable and node_executable.startswith("/opt/homebrew/"):
        node_exec = f'\n    (literal "{node_executable}")'
        extra_reads += '\n    (subpath "/opt/homebrew/Cellar")\n    (subpath "/opt/homebrew/opt")'
        extra_reads += '\n    (literal "/opt/homebrew/bin/node")'
    executable_rules = """    (literal "/usr/bin/python3")
    (subpath "/Library/Developer/CommandLineTools")
    (subpath "/usr/local/bin")
    (subpath "/usr/local/lib")""" + node_exec
    if python_home:  # read-only interpreter tree; its binary is the one extra program that may run
        real_home = os.path.realpath(python_home)
        executable_rules += f'\n    (literal "{real_home}/bin/python3.12")'
        extra_reads += f'\n    (subpath "{real_home}")'
    runtime_reads = '    (subpath "/usr/local")\n    (subpath "/Library/Developer/CommandLineTools")'
    browser_denials = ""
    if browser_executable:
        executable_rules = ('    (literal "/bin/zsh")\n'
                            f'    (literal "{browser_executable}")')
        runtime_reads = '    (literal "/bin/zsh")'
        browser_denials = '(deny process-fork)\n(deny file-read* (subpath "/Users"))'
    return f"""(version 1)
(deny default)
(import "system.sb")
(allow process-exec*
{executable_rules}
)
(allow process-info* (target self))
(allow signal (target self))
(allow file-read-metadata)
(allow file-read*
    (subpath "/usr/lib")
    (subpath "/usr/bin")
    (subpath "/usr/share")
    (subpath "/System/Library")
{runtime_reads}
    (literal "/dev/null")
    (literal "/dev/urandom")
    (literal "/dev/random")
    (subpath "{real_tmp_dir}"){extra_reads}
)
(allow file-write*
    (subpath "{real_tmp_dir}")
    (literal "/dev/null")
)
(deny network*)
(deny mach-lookup (global-name-regex #"^.*$"))
{browser_denials}
"""


def _kill_pg(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_bounded_popen(
    args: list,
    *,
    cwd: str,
    env: Dict[str, str],
    stdin_data: Optional[str],
    timeout_s: float,
    max_output_bytes: int,
    max_stdin_bytes: int = DEFAULT_MAX_STDIN_BYTES,
    cancel_event: Optional[threading.Event] = None,
) -> SandboxResult:
    """Run subprocess in its own process group with:
    - hard wall deadline & live cancellation polling (cancel_event),
    - non-blocking bounded stdin write multiplexed inside the select() deadline loop (no stdin deadlock!),
    - live streaming stdout/stderr byte caps with immediate process-group SIGKILL.
    """
    stdin_bytes: bytes = b""
    if stdin_data is not None:
        stdin_bytes = stdin_data.encode("utf-8")
        if len(stdin_bytes) > max_stdin_bytes:
            return SandboxResult(
                ok=False,
                returncode=-1,
                stdout="",
                stderr=f"STDIN_LIMIT_EXCEEDED (> {max_stdin_bytes} bytes, got {len(stdin_bytes)})",
                timed_out=False,
                output_exceeded=False,
                cancelled=False,
            )

    if cancel_event is not None and cancel_event.is_set():
        return SandboxResult(
            ok=False,
            returncode=-1,
            stdout="",
            stderr="CANCELLED_BEFORE_START",
            cancelled=True,
        )

    proc = subprocess.Popen(
        args,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    out_chunks = bytearray()
    err_chunks = bytearray()
    timed_out = False
    output_exceeded = False
    cancelled = False
    deadline = time.monotonic() + max(0.05, timeout_s)

    read_fds = [proc.stdout, proc.stderr]
    write_fds = []
    stdin_view = memoryview(stdin_bytes)
    stdin_pos = 0

    os.set_blocking(proc.stdout.fileno(), False)
    os.set_blocking(proc.stderr.fileno(), False)
    if stdin_bytes:
        os.set_blocking(proc.stdin.fileno(), False)
        write_fds.append(proc.stdin)
    else:
        try:
            proc.stdin.close()
        except Exception:
            pass

    try:
        while read_fds or write_fds:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                _kill_pg(proc)
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out = True
                _kill_pg(proc)
                break
            r_ready, w_ready, _ = select.select(read_fds, write_fds, [], min(0.1, rem))

            for wstream in w_ready:
                try:
                    n_written = os.write(wstream.fileno(), stdin_view[stdin_pos : stdin_pos + 16384])
                    stdin_pos += n_written
                    if stdin_pos >= len(stdin_bytes):
                        write_fds.remove(wstream)
                        try:
                            wstream.close()
                        except Exception:
                            pass
                except BlockingIOError:
                    continue
                except OSError as exc:
                    if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                        continue
                    # BrokenPipe / child exited before reading all stdin: close stdin cleanly and keep draining outputs
                    if wstream in write_fds:
                        write_fds.remove(wstream)
                    try:
                        wstream.close()
                    except Exception:
                        pass

            for stream in r_ready:
                try:
                    chunk = stream.read(4096)
                except BlockingIOError:
                    continue
                if not chunk:
                    read_fds.remove(stream)
                    continue
                if stream is proc.stdout:
                    out_chunks.extend(chunk)
                    if len(out_chunks) > max_output_bytes:
                        output_exceeded = True
                        _kill_pg(proc)
                        break
                else:
                    err_chunks.extend(chunk)
                    if len(err_chunks) > max_output_bytes:
                        output_exceeded = True
                        _kill_pg(proc)
                        break
            if output_exceeded:
                break

        if not timed_out and not output_exceeded and not cancelled:
            while proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    _kill_pg(proc)
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    timed_out = True
                    _kill_pg(proc)
                    break
                try:
                    proc.wait(timeout=min(0.1, rem))
                except subprocess.TimeoutExpired:
                    continue
            if timed_out or cancelled:
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        else:
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
    finally:
        if proc.poll() is None:
            _kill_pg(proc)
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
        for s in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if s is not None and not s.closed:
                    s.close()
            except Exception:
                pass

    rc = proc.returncode if proc.returncode is not None else -9
    stdout_s = out_chunks[:max_output_bytes].decode("utf-8", "replace")
    stderr_s = err_chunks[:max_output_bytes].decode("utf-8", "replace")
    if timed_out:
        stderr_s += f"\nTIMEOUT after {timeout_s}s"
    if output_exceeded:
        stderr_s += f"\nOUTPUT_LIMIT_EXCEEDED (> {max_output_bytes} bytes)"
    if cancelled:
        stderr_s += "\nCANCELLED_BY_ABORT_EVENT"

    return SandboxResult(
        ok=(rc == 0 and not timed_out and not output_exceeded and not cancelled),
        returncode=rc,
        stdout=stdout_s,
        stderr=stderr_s,
        timed_out=timed_out,
        output_exceeded=output_exceeded,
        cancelled=cancelled,
    )


def modern_python_available() -> bool:
    """True when the downloaded Python 3.12 and its sandbox libraries are present and executable."""
    return PY312_BIN.is_file() and os.access(PY312_BIN, os.X_OK) and PY312_LIBS_DIR.is_dir()


def run_python_sandboxed(
    code: str,
    *,
    runtime: str = "system",
    stdin_data: Optional[str] = None,
    extra_files: Optional[Dict[str, str]] = None,
    timeout_s: float = 8.0,
    max_output_chars: int = 8192,
    max_fsize_mb: int = 16,
    max_stdin_bytes: int = DEFAULT_MAX_STDIN_BYTES,
    cancel_event: Optional[threading.Event] = None,
) -> SandboxResult:
    """Execute Python code in a strict deny-default macOS Seatbelt sandbox with fail-closed rlimits.

    runtime="system" (default, every pre-V7 caller): /usr/bin/python3 3.9 + pure-Python sandbox_libs.
    runtime="py312": the downloaded Python 3.12 + numpy/scipy/sympy/networkx/z3/pandas/pillow/matplotlib,
    same profile otherwise (no network, no Mach IPC, no fork, writes only in the temp dir), both read-only."""
    if runtime not in ("system", "py312"):
        raise ValueError("runtime must be 'system' or 'py312'")
    if runtime == "py312" and not modern_python_available():
        return SandboxResult(False, -1, "", "Python 3.12 runtime is not installed (runtime/python3.12)")
    libs_dir = PY312_LIBS_DIR if runtime == "py312" else SANDBOX_LIBS_DIR
    real_libs = os.path.realpath(str(libs_dir)) if libs_dir.is_dir() else None
    libs_setup = f"sys.path.append({real_libs!r})\n" if real_libs else ""
    wrapper = (
        "import resource, sys\n"
        f"_cpu = {max(1, int(timeout_s))}\n"
        f"_fsize = {max_fsize_mb * 1024 * 1024}\n"
        "# Fail-closed on CPU and file-size limits\n"
        "resource.setrlimit(resource.RLIMIT_CPU, (_cpu, _cpu))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE, (_fsize, _fsize))\n"
        f"{libs_setup}"
        "with open('user_code.py', 'r', encoding='utf-8') as _f:\n"
        "    _src = _f.read()\n"
        "exec(compile(_src, 'user_code.py', 'exec'), {'__name__': '__main__'})\n"
    )
    with tempfile.TemporaryDirectory(prefix="qwen4_sbx_") as tmpd:
        real_tmp = os.path.realpath(tmpd)
        (Path(real_tmp) / "user_code.py").write_text(code, encoding="utf-8")
        if extra_files:
            for rel, content in extra_files.items():
                p = Path(real_tmp) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
        runner = Path(real_tmp) / "_runner.py"
        runner.write_text(wrapper, encoding="utf-8")
        if runtime == "py312":
            profile = build_deny_default_profile(real_tmp, extra_read_dirs=[real_libs] if real_libs else None,
                                                 python_home=str(PY312_HOME))
            interpreter = os.path.realpath(str(PY312_BIN))
        else:
            profile = build_deny_default_profile(real_tmp, extra_read_dirs=[real_libs] if real_libs else None)
            interpreter = "/usr/bin/python3"
        env = {
            "PATH": "/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": real_tmp,
            "HOME": real_tmp,
        }
        if runtime == "py312":
            env.update(MPLBACKEND="Agg", MPLCONFIGDIR=real_tmp, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
        return _run_bounded_popen(
            ["sandbox-exec", "-p", profile, interpreter, "-I", str(runner)],
            cwd=real_tmp,
            env=env,
            stdin_data=stdin_data,
            timeout_s=timeout_s + 1.5,
            max_output_bytes=max_output_chars * 2,
            max_stdin_bytes=max_stdin_bytes,
            cancel_event=cancel_event,
        )


def find_node_executable() -> Optional[str]:
    for path in _NODE_PATHS:
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            continue
        resolved = os.path.realpath(path)
        if (resolved == path or re.fullmatch(r"/opt/homebrew/Cellar/node(?:@[0-9]+)?/[\w.+-]+/bin/node", resolved)
                or resolved.startswith(("/usr/local/bin/", "/usr/local/lib/"))):
            return resolved
    return None


def node_sandbox_command(real_tmp: str, node: str) -> list:
    profile = build_deny_default_profile(real_tmp, node_executable=node)
    return ["/usr/bin/sandbox-exec", "-p", profile, node, "--max-old-space-size=128"]


def run_node_sandboxed(
    js_code: str,
    *,
    check_only: bool = False,
    stdin_data: Optional[str] = None,
    timeout_s: float = 8.0,
    max_output_chars: int = 8192,
    max_stdin_bytes: int = DEFAULT_MAX_STDIN_BYTES,
    cancel_event: Optional[threading.Event] = None,
) -> SandboxResult:
    """Execute or syntax-check JS code inside the same strict deny-default macOS Seatbelt sandbox."""
    node = find_node_executable()
    if node is None:
        return SandboxResult(False, -1, "", "No executable Node in /opt/homebrew/bin or /usr/local/bin")
    with tempfile.TemporaryDirectory(prefix="qwen4_js_sbx_") as tmpd:
        real_tmp = os.path.realpath(tmpd)
        jp = Path(real_tmp) / "script.js"
        jp.write_text(js_code, encoding="utf-8")
        env = {"PATH": "/usr/bin:/bin", "TMPDIR": real_tmp, "HOME": real_tmp}
        args = node_sandbox_command(real_tmp, node)
        if check_only:
            args.append("--check")
        args.append(str(jp))
        return _run_bounded_popen(
            args,
            cwd=real_tmp,
            env=env,
            stdin_data=stdin_data,
            timeout_s=timeout_s + 1.5,
            max_output_bytes=max_output_chars * 2,
            max_stdin_bytes=max_stdin_bytes,
            cancel_event=cancel_event,
        )
