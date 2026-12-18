"""First tool set for the harness (Phase 1-3).

Each tool declares an OpenAI function schema (sent unchanged on every turn: the tool block sits at the very
front of the Qwen4 prompt, so changing it mid-task would discard the cached prefix) and a handler. Handlers
return a ToolResult: ``text`` is what the model reads (bounded), ``data`` is the host-owned evidence that the
event log and the final "what actually ran" ledger are built from. Model code only ever runs inside the
deny-default Seatbelt sandbox, on a copy of the workspace, with no network.
"""
from __future__ import annotations

import difflib
import heapq
import json
import re
import secrets
import signal
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..verifiers.sandbox import modern_python_available, run_python_sandboxed
from ..verifiers.svg_runtime import validate_html_svg
from . import web_vendor
from .protocol import resolve_block
from .workspace import MAX_FILE_BYTES, Workspace, WorkspaceError

MAX_TOOL_TEXT = 6000
# Decided once per process so the tool list (sent at the front of every prompt) never changes mid-task.
PY_RUNTIME = "py312" if modern_python_available() else "system"
PY_LABEL = ("Python 3.12 with numpy, scipy, sympy, networkx, z3, pandas, pillow and matplotlib (Agg)"
            if PY_RUNTIME == "py312" else "Python 3.9 with sympy")


@dataclass
class ToolResult:
    text: str
    ok: bool = True
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolContext:
    workspace: Workspace
    reply_content: str = ""  # the visible reply that carried the call (for fenced-block handles)
    cancel: Optional[threading.Event] = None
    max_seconds: float = 60.0
    # For sub-agents: the only files/folders ("dir/") they may write; None means the whole task folder.
    write_scope: Optional[List[str]] = None
    # For isolated project replicas (e.g. Max mode on existing projects): project this subfolder as sandbox root '.'.
    sandbox_root_prefix: Optional[str] = None
    fast: bool = False


def _check_scope(ctx: ToolContext, path: str) -> None:
    if ctx.write_scope is None:
        return
    from .dispatch import covers
    normalized = "/".join(ctx.workspace._parts(path))
    if not covers(ctx.write_scope, normalized):
        raise WorkspaceError(f"you may only write inside: {', '.join(ctx.write_scope)} (ask the coordinator "
                             "in your report if another file must change)")


@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[[ToolContext, Dict[str, Any]], ToolResult]

    def spec(self) -> Dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _clip(text: str, limit: int = MAX_TOOL_TEXT) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return text[:head] + f"\n...[{len(text) - limit} characters omitted]...\n" + text[-(limit - head):]


def _content_from(ctx: ToolContext, args: Dict[str, Any], what: str) -> str:
    has_block, has_content = "block" in args, "content" in args
    if has_block and has_content and isinstance(args["content"], str):
        # Real-model finding (overnight 2026-12-08): the model often sends both, then loops on the refusal.
        # The literal text it gave is unambiguous, so use it and ignore the block number.
        has_block = False
    if has_block == has_content:
        raise WorkspaceError(f"give exactly one of 'block' (a fenced block number in this reply) or '{what}'")
    if has_content:
        return args["content"]
    code, error = resolve_block(ctx.reply_content, args["block"])
    if error:
        raise WorkspaceError(error)
    return code


def _obj(props: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


# ---------------------------------------------------------------------------------------------- handlers
LARGE_OVERWRITE_LINES = 150


def _vendor_after_write(ctx, path: str) -> str:
    """After a page is written, copy the offline libraries it loads into the task folder; returns a note."""
    if not path.lower().endswith((".html", ".htm")):
        return ""
    try:
        return web_vendor.copy_note(web_vendor.ensure_copied(ctx.workspace, path, ctx.workspace.read_text(path)))
    except WorkspaceError as exc:
        return f"\n[could not copy an offline library: {exc}]"


def _write_file(ctx, args):
    _check_scope(ctx, args["path"])
    content = _content_from(ctx, args, "content")
    appended = bool(args.get("append"))
    prev_lines = 0
    if appended:
        try:
            content = ctx.workspace.read_text(args["path"]) + content
        except WorkspaceError:
            pass  # nothing there yet: the first part
    else:
        try:
            prev = ctx.workspace.read_text(args["path"])
            prev_lines = prev.count("\n") + (0 if prev.endswith("\n") or not prev else 1)
        except WorkspaceError:
            prev_lines = 0
    size = ctx.workspace.write_text(args["path"], content)
    lines = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
    verb = "appended to" if appended else "wrote"
    msg = f"{verb} {args['path']} (now {lines} lines, {size} bytes)"
    if not appended and prev_lines >= LARGE_OVERWRITE_LINES and lines >= LARGE_OVERWRITE_LINES:
        msg += ("\n[Tip: for targeted updates to existing large files, edit_file (single or batch edits) "
                "is much faster than rewriting the whole file.]")
    msg += _vendor_after_write(ctx, args["path"])
    return ToolResult(msg, data={"path": args["path"], "bytes": size, "lines": lines})


def _assemble_files(ctx, args):
    _check_scope(ctx, args["path"])
    parts = args["parts"]
    if not parts:
        raise WorkspaceError("give the source paths in order")
    target = ctx.workspace.resolve(args["path"], for_write=True)
    chunks = []
    total = 0
    for part in parts:
        if ctx.workspace.resolve(part, must_exist=True) == target:
            raise WorkspaceError("use a separate output path so the original fragments can be reused")
        chunk = ctx.workspace.read_text(part)
        total += len(chunk.encode("utf-8"))
        if total > MAX_FILE_BYTES:
            raise WorkspaceError("assembled file exceeds the workspace file size limit")
        chunks.append(chunk)
    ctx.workspace.write_text(args["path"], "".join(chunks))
    return ToolResult(f"Assembled {len(parts)} parts into {args['path']} ({total} bytes)."
                      + _vendor_after_write(ctx, args["path"]),
                      data={"path": args["path"], "bytes": total})


def _read_file(ctx, args):
    summary = web_vendor.library_summary(args["path"])
    if summary is not None:
        return ToolResult(summary, data={"path": args["path"], "library": True})
    text = ctx.workspace.read_text(args["path"])
    lines = text.splitlines()
    start = max(1, int(args.get("start_line", 1)))
    count = max(1, min(400, int(args.get("max_lines", 200))))
    chunk = lines[start - 1:start - 1 + count]
    body = "\n".join(f"{start + i:5d}  {line}" for i, line in enumerate(chunk))
    more = len(lines) - (start - 1 + len(chunk))
    tail = f"\n[{more} more lines; read again with start_line={start + len(chunk)}]" if more > 0 else ""
    return ToolResult(_clip(body + tail), data={"path": args["path"], "lines_total": len(lines)})


def _edit_match_hint(text: str, old: str, count: int) -> str:
    if count > 1:
        line_numbers, cursor, line = [], 0, 1
        for _ in range(min(count, 20)):
            match = text.find(old, cursor)
            if match < 0:
                break
            line += text.count("\n", cursor, match)
            line_numbers.append(str(line))
            line += text.count("\n", match, match + len(old))
            cursor = match + len(old)
        if not line_numbers:
            return ""
        suffix = " (first 20)" if count > 20 else ""
        return "\nMatch start lines: " + ", ".join(line_numbers) + suffix

    lines = text.split("\n")
    normalized = re.sub(r"\s+", "", old)
    position = re.sub(r"\s+", "", text).find(normalized) if normalized else -1
    exact_whitespace = position >= 0
    if exact_whitespace:
        for run in re.finditer(r"\S+", text):
            if position < len(run[0]):
                line_index = text.count("\n", 0, run.start() + position)
                break
            position -= len(run[0])
    else:
        # Rank a small shortlist before applying the more expensive sequence comparison.
        anchor = max((line.strip()[:160] for line in old.split("\n")[:6]), key=len)
        words = set(re.findall(r"\w+", anchor))

        def candidate(index):
            sample = lines[index][:320].strip()[:160]
            return len(words.intersection(re.findall(r"\w+", sample))), -abs(len(sample) - len(anchor)), -index

        shortlist = heapq.nlargest(48, range(len(lines)), key=candidate)
        matcher = difflib.SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(anchor)

        def similarity(index):
            matcher.set_seq1(lines[index][:320].strip()[:160])
            return matcher.ratio()

        line_index = max(shortlist, key=similarity)

    start = max(0, min(line_index - 2, len(lines) - 6))
    label = ("The old text matches after normalizing whitespace. Copy the exact text below."
             if exact_whitespace else "Closest matching region (copy the exact old text before retrying).")
    excerpt = [f"{index + 1:5d}  {line[:175]}{'…' if len(line) > 175 else ''}"
               for index, line in enumerate(lines[start:start + 6], start)]
    return "\n" + label + "\n" + "\n".join(excerpt)


def _apply_file_edits(workspace, path, pairs, *, batch):
    try:
        return workspace.edit_many(path, pairs) if batch else [workspace.edit(path, *pairs[0])]
    except WorkspaceError as error:
        match = re.match(r"^(?:edit #(\d+): )?old text occurs (\d+) times in ", str(error))
        if not match:
            raise
        index, count = int(match[1] or 1) - 1, int(match[2])
        try:
            text = workspace.read_text(path)
        except (OSError, UnicodeError, WorkspaceError):
            raise error from None
        # The batch was rolled back. Rebuild the in-memory state at the failed edit for accurate line numbers.
        for old, new in pairs[:index]:
            if text.count(old) != 1:
                raise error from None
            text = text.replace(old, new, 1)
        hint = _edit_match_hint(text, pairs[index][0], count)
        raise WorkspaceError(str(error) + hint) from error


def _edit_file(ctx, args):
    _check_scope(ctx, args["path"])
    has_edits = "edits" in args
    has_single = "old" in args or "new" in args
    if has_edits and has_single:
        raise WorkspaceError("pass either ('old' and 'new') or 'edits', not both")
    if has_edits:
        raw_edits = args["edits"]
        if not isinstance(raw_edits, list) or not raw_edits:
            raise WorkspaceError("edits must be a non-empty list of {old, new} objects")
        pairs = []
        for idx, item in enumerate(raw_edits, 1):
            if not isinstance(item, dict) or "old" not in item or "new" not in item:
                raise WorkspaceError(f"edit #{idx}: each item must be an object with 'old' and 'new' strings")
            pairs.append((item["old"], item["new"]))
        lines = _apply_file_edits(ctx.workspace, args["path"], pairs, batch=True)
        return ToolResult(
            f"applied {len(lines)} edits to {args['path']} at lines {', '.join(map(str, lines))}"
            + _vendor_after_write(ctx, args["path"]),
            data={"path": args["path"], "lines": lines, "count": len(lines)},
        )
    if "old" not in args or "new" not in args:
        raise WorkspaceError("give either ('old' and 'new') or 'edits'")
    line, = _apply_file_edits(ctx.workspace, args["path"], [(args["old"], args["new"])], batch=False)
    return ToolResult(f"edited {args['path']} at line {line}" + _vendor_after_write(ctx, args["path"]), data={"path": args["path"], "line": line})


def _list_files(ctx, args):
    rows = ctx.workspace.listing(args.get("path", "."))
    if not rows:
        return ToolResult("(no files yet)")
    return ToolResult(_clip("\n".join(f"{size:>9}  {rel}" for rel, size in rows)), data={"files": len(rows)})


def _search_files(ctx, args):
    needle = args["text"]
    if not needle:
        raise WorkspaceError("text must not be empty")
    hits = []
    for rel, _ in ctx.workspace.files():
        if web_vendor.is_vendor_copy(rel):
            continue  # library copies: one-line minified code would only flood the results
        try:
            for n, line in enumerate(ctx.workspace.read_text(rel).splitlines(), 1):
                if needle in line:
                    hits.append(f"{rel}:{n}: {line.strip()[:200]}")
        except (WorkspaceError, UnicodeDecodeError):
            continue
        if len(hits) >= 100:
            break
    return ToolResult(_clip("\n".join(hits) or "no matches"), data={"matches": len(hits)})


def _replica_prefix(ctx: ToolContext) -> Optional[str]:
    if not ctx.sandbox_root_prefix:
        return None
    parts = ctx.workspace._parts(ctx.sandbox_root_prefix)
    return "/".join(parts) + "/" if parts else None


def _sandbox_snapshot(ctx: ToolContext, max_bytes: int = 16 * 1024 * 1024) -> Dict[str, str]:
    prefix = _replica_prefix(ctx)
    if prefix is None:
        return ctx.workspace.snapshot(max_bytes=max_bytes)
    out: Dict[str, str] = {}
    total = 0
    for rel, size in ctx.workspace.files():
        if not rel.startswith(prefix) or web_vendor.is_vendor_copy(rel):
            continue
        total += size
        if total > max_bytes:
            raise WorkspaceError("isolated replica is too large to copy into the sandbox")
        try:
            out[rel[len(prefix):]] = ctx.workspace.read_text(rel)
        except (WorkspaceError, UnicodeDecodeError):
            continue
    return out


def _resolve_sandbox_rel(ctx: ToolContext, raw_path: str) -> Tuple[str, str]:
    """Return (workspace_rel, sandbox_rel). When sandbox_root_prefix is active, map paths into the replica."""
    prefix = _replica_prefix(ctx)
    if prefix is None:
        rel = ctx.workspace.resolve(raw_path, must_exist=True).relative_to(ctx.workspace.root).as_posix()
        return rel, rel
    norm = "/".join(ctx.workspace._parts(raw_path))
    if norm.startswith(prefix):
        ws_rel = ctx.workspace.resolve(norm, must_exist=True).relative_to(ctx.workspace.root).as_posix()
        return ws_rel, ws_rel[len(prefix):]
    candidate = prefix + norm
    try:
        ws_rel = ctx.workspace.resolve(candidate, must_exist=True).relative_to(ctx.workspace.root).as_posix()
        return ws_rel, ws_rel[len(prefix):]
    except WorkspaceError:
        raise WorkspaceError(f"{raw_path} is not inside your isolated replica {prefix}") from None


def _sandbox_python(ctx, code, timeout, stdin_data=None):
    files = _sandbox_snapshot(ctx)
    files.pop("user_code.py", None)
    files.pop("_runner.py", None)
    res = run_python_sandboxed("import sys\nsys.path.insert(0, '.')\n" + code, extra_files=files, stdin_data=stdin_data,
                               timeout_s=timeout, max_output_chars=16384, cancel_event=ctx.cancel, runtime=PY_RUNTIME)
    if res.ok:
        status = "ok"
    elif res.timed_out or res.returncode == -signal.SIGXCPU:
        status = "timed out (time limit reached)"
    elif res.cancelled:
        status = "cancelled"
    elif res.output_exceeded:
        status = "output limit exceeded"
    else:
        status = f"exit {res.returncode}"
    return res, status


def _run_python(ctx, args):
    given = [k for k in ("path", "block", "code") if k in args]
    if len(given) != 1:
        raise WorkspaceError("give exactly one of 'path', 'block' or 'code'")
    if given[0] == "path":
        raw_path = args["path"]
        ws_rel, rel = _resolve_sandbox_rel(ctx, raw_path)
        src = ctx.workspace.read_text(ws_rel)
        if rel not in ("user_code.py", "_runner.py"):
            # Execute the workspace file in-place so __file__, sys.argv, from __future__, and tracebacks match python3 <path>.
            code = f"import runpy\nsys.argv = [{rel!r}]\nrunpy.run_path({rel!r}, run_name='__main__')\n"
        else:
            code = (f"import os as _os\n_src = {src!r}\n"
                    f"exec(compile(_src, {rel!r}, 'exec'), {{'__name__': '__main__', '__file__': _os.path.abspath({rel!r})}})\n")
    elif given[0] == "block":
        src = _content_from(ctx, {"block": args["block"]}, "code")
        code = (f"import os as _os\n_src = {src!r}\n"
                "exec(compile(_src, 'user_code.py', 'exec'), {'__name__': '__main__', '__file__': _os.path.abspath('user_code.py')})\n")
    else:
        src = args["code"]
        code = (f"import os as _os\n_src = {src!r}\n"
                "exec(compile(_src, 'user_code.py', 'exec'), {'__name__': '__main__', '__file__': _os.path.abspath('user_code.py')})\n")
    timeout = max(1.0, min(float(args.get("timeout", 20)), ctx.max_seconds))
    res, status = _sandbox_python(ctx, code, timeout)
    text = f"[{status}]\nSTDOUT:\n{res.stdout}" + (f"\nSTDERR:\n{res.stderr}" if res.stderr.strip() else "")
    return ToolResult(_clip(text), ok=res.ok, data={"status": status, "returncode": res.returncode,
                                                     "stdout_chars": len(res.stdout)})




def _run_tests(ctx, args):
    path = args["path"]
    ws_rel, sandbox_rel = _resolve_sandbox_rel(ctx, path)
    if not re.fullmatch(r"(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py", sandbox_rel):
        raise WorkspaceError("path must be a .py test file with a plain module name")
    ctx.workspace.resolve(ws_rel, must_exist=True)
    module = sandbox_rel[:-3].replace("/", ".")
    # The verdict line carries a secret that only arrives on stdin (read, then closed, before any test code is
    # imported), so nothing the tests print can pass for it; only the final stdout line is accepted.
    nonce = secrets.token_hex(16)
    code = ("import json, unittest\n"
            "_nonce = sys.stdin.readline().strip()\n"
            "sys.stdin.close()\n"
            f"suite = unittest.defaultTestLoader.loadTestsFromName({module!r})\n"
            "result = unittest.TextTestRunner(verbosity=2).run(suite)\n"
            "sys.stdout.flush()\n"
            "print('\\n__RESULT_' + _nonce + ' ' + json.dumps({'run': result.testsRun, 'failures': "
            "len(result.failures), 'errors': len(result.errors), 'skipped': len(result.skipped)}))\n")
    timeout = max(1.0, min(float(args.get("timeout", 30)), ctx.max_seconds))
    res, status = _sandbox_python(ctx, code, timeout, stdin_data=nonce + "\n")
    last = res.stdout.rstrip().rsplit("\n", 1)[-1]
    summary = None
    if last.startswith(f"__RESULT_{nonce} "):
        try:
            summary = json.loads(last.split(" ", 1)[1])
        except ValueError:
            summary = None
    passed = bool(summary) and summary["run"] > 0 and summary["failures"] == 0 and summary["errors"] == 0 and res.ok
    head = (f"[{'PASSED' if passed else 'FAILED'}] ran {summary['run']}, failures {summary['failures']}, "
            f"errors {summary['errors']}" if summary else f"[FAILED] test run did not complete ({status})")
    if passed:
        # Keep passing tool output compact so subsequent turns don't re-read hundreds of lines of unittest verbosity=2 spam.
        user_lines = [ln for ln in res.stdout.splitlines() if not ln.startswith(f"__RESULT_{nonce} ")]
        user_out = "\n".join(user_lines).strip()
        body = f"{head}\nSTDOUT:\n{_clip(user_out, 400)}" if user_out else head
    else:
        body = _clip(head + "\n" + res.stderr + res.stdout)
    return ToolResult(body, ok=passed,
                      data={"path": path, "passed": passed, "summary": summary, "status": status})


def _check_web(ctx, args):
    page = ctx.workspace.read_text(args["path"])
    copied = web_vendor.ensure_copied(ctx.workspace, args["path"], page)
    html, missing = web_vendor.inline_local_scripts(ctx.workspace, args["path"], page)
    own, _ = web_vendor.inline_local_scripts(ctx.workspace, args["path"], page, own_only=True)
    animated = bool(args.get("animated", False))
    # URL and element-id rules apply to the page and the model's own scripts, not to library code.
    verdict = validate_html_svg(html, required_ids=list(args.get("required_ids") or []),
                                required_substrings=["<html", "</html>"], forbidden_substrings=["http://", "https://"],
                                require_svg=bool(args.get("svg", False)), require_motion=animated,
                                scope_html=own)
    failed = list(verdict.get("failed") or [])
    passed = bool(verdict.get("passed"))
    if missing:
        failed.append("missing local script: " + ", ".join(missing))
        passed = False
    if passed:
        score = verdict.get("score")
        score_note = f" (score={score})" if score is not None else ""
        text = f"[PASSED] {args['path']}{score_note}: all web checks passed"
    else:
        head = "[FAILED] " + ", ".join(map(str, failed))
        details = json.dumps(verdict.get("details"), ensure_ascii=False, default=str)
        if any(str(f).startswith("no:http") for f in failed):
            head += "\n" + web_vendor.LIBS_NOTE
        if any(str(f).startswith("id:") for f in failed):
            present = list(dict.fromkeys(re.findall(r"""\bid\s*=\s*["']([^"'<>\s]+)["']""", own)))
            head += ("\nElement ids in this page: " + ", ".join(present[:60]) if present
                     else "\nThis page has no element ids.")
        paused = ((verdict.get("details") or {}).get("runtime_sim") or {}).get("paused_changed")
        if "js_pause_works" in failed and paused:
            head += ("\nAfter clicking the pause control, these kept changing for 10 frames: " + "; ".join(paused)
                     + ". Pausing must stop what was animating before; the control's own label or a toast may change.")
        text = _clip(head + "\n" + details, 3000)
    text += web_vendor.copy_note(copied)
    verified = []
    if passed:
        checks = verdict.get("checks") or {}
        if checks.get("js_dynamic_motion"):
            verified.append("motion")
        sim = (verdict.get("details") or {}).get("runtime_sim") or {}
        if sim.get("has_toggle") and checks.get("js_pause_works"):
            verified.append("pause")
    return ToolResult(text, ok=passed,
                      data={"path": args["path"], "passed": passed, "failed": failed,
                            "score": verdict.get("score"), "verified": verified,
                            "page_ids": list(dict.fromkeys(re.findall(r"""\bid\s*=\s*["']([^"'<>\s]+)["']""", own)))})


# ---------------------------------------------------------------------------------------------- registry
_PATH = {"type": "string", "description": "path relative to the task folder"}
_BLOCK = {"type": "integer", "description": "number of a fenced code block in this same reply (1 = first)"}

TOOLS: Dict[str, Tool] = {t.name: t for t in (
    Tool("write_file", "Create or overwrite a file. Pass the file text directly in 'content' (do not repeat the "
         "code in your reply). Use append=true only to extend an existing file. "
         "Omit 'block' unless referencing a fenced code block already in your "
         "reply; never pass both 'block' and 'content'.",
         _obj({"path": _PATH, "block": _BLOCK,
               "content": {"type": "string", "description": "file text to write (preferred); omit if you pass block"},
               "append": {"type": "boolean", "description": "add to the end of the file instead of replacing it"}},
              ["path"]), _write_file),
    Tool("assemble_files", "Join UTF-8 workspace fragments verbatim in order into one final file.",
         _obj({"path": _PATH, "parts": {"type": "array", "items": {"type": "string"}}}, ["path", "parts"]),
         _assemble_files),
    Tool("read_file", "Read a text file with line numbers.",
         _obj({"path": _PATH, "start_line": {"type": "integer"}, "max_lines": {"type": "integer"}}, ["path"]),
         _read_file),
    Tool("edit_file", "Replace exact, unique text in a file: pass ('old', 'new') for a single change, or a compact "
         "single-line JSON list edits=[{\"old\": ..., \"new\": ...}, ...] applied atomically in order.",
         _obj({"path": _PATH, "old": {"type": "string"}, "new": {"type": "string"},
               "edits": {"type": "array", "description": "compact single-line batch list of {\"old\": str, \"new\": str} applied atomically"}},
              ["path"]),
         _edit_file),
    Tool("list_files", "List files in the task folder.", _obj({"path": _PATH}, []), _list_files),
    Tool("search_files", "Find lines containing some exact text in the task folder.",
         _obj({"text": {"type": "string"}}, ["text"]), _search_files),
    Tool("run_python", f"Run {PY_LABEL} offline in a temporary copy of the task folder. Files Python writes or "
         "changes there are discarded. To save files use write_file, edit_file, or assemble_files. "
         "Give 'path', or 'block', or short 'code'. Print what you need to see.",
         _obj({"path": _PATH, "block": _BLOCK, "code": {"type": "string"}, "timeout": {"type": "number"}}, []),
         _run_python),
    Tool("run_tests", "Run a unittest file from the task folder in the sandbox and report pass/fail.",
         _obj({"path": _PATH, "timeout": {"type": "number"}}, ["path"]), _run_tests),
    Tool("check_web", "Check an HTML file: structure, script errors, required element ids, and (animated=true) "
         "that something actually moves. " + web_vendor.LIBS_NOTE,
         _obj({"path": _PATH, "animated": {"type": "boolean"}, "svg": {"type": "boolean"},
               "intermediate": {"type": "boolean", "description": "integration check while still building"},
               "required_ids": {"type": "array"}}, ["path"]), _check_web),
)}


def tool_specs(names: List[str]) -> List[Dict[str, Any]]:
    return [TOOLS[n].spec() for n in names]


def schemas(names: List[str]) -> Dict[str, Dict[str, Any]]:
    return {n: TOOLS[n].parameters for n in names}


def execute(name: str, ctx: ToolContext, args: Dict[str, Any]) -> ToolResult:
    """Run one validated call. Refusals and tool failures come back as results the model can act on."""
    try:
        return TOOLS[name].handler(ctx, args)
    except WorkspaceError as exc:
        return ToolResult(f"[REFUSED] {exc}", ok=False, data={"refused": str(exc)})
    except (ValueError, TypeError, OSError) as exc:
        return ToolResult(f"[ERROR] {type(exc).__name__}: {exc}", ok=False, data={"error": type(exc).__name__})
