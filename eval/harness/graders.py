"""Hardened, anti-spoofing, deny-default sandboxed graders for Qwen4-35B-Max benchmarks.
Addresses Codex Critical #1/#2 and Pre-Mortem Checklist A4 findings:

Trust Boundary Architecture (Explicit):
1. Host-Escape Boundary (Kernel-Enforced):
   Every untrusted candidate runs inside a deny-default macOS Seatbelt sandbox with zero network,
   zero Mach IPC, zero fork, zero /Users or shared /tmp access, fail-closed RLIMIT_CPU/FSIZE,
   bounded non-blocking stdin pipe writing, live output byte cap, and process-group SIGKILL.
2. Parent-Child Verdict Boundary (Process + Nonce Isolation):
   - Hidden tests/targets and random per-run cryptographic nonces are passed strictly via stdin and cleared
     from sys.stdin before candidate compilation/execution.
   - Candidate stdout/stderr inside Python are captured by a hard-capped _BoundedTextSink (32 KiB) so
     in-process print floods cannot OOM the child process before RLIMIT_CPU trips.
   - For audit_code_repro, buggy and fixed targets execute in TWO COMPLETELY SEPARATE sandboxed subprocesses.
   - Note: In python_unittest, hidden tests must import candidate objects in-process to exercise Python APIs;
     kernel Seatbelt protects host assets while nonce + cleared stdin + bounded sinks block stdout/exit spoofing.
3. Immutable Historical Records:
   Re-grading historical JSONL files MUST use `regrade_jsonl_versioned(...)`, which writes a new versioned
   file and refuses to overwrite raw experiment logs.
"""
from __future__ import annotations

import ast
import datetime
import json
import os
import re
import secrets
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.verifiers.sandbox import build_deny_default_profile, _run_bounded_popen
from src.verifiers.svg_runtime import validate_html_svg

# Disallow source-code/bytecode introspection cheats in audit_code_repro scripts
_FORBIDDEN_REPRO_ATTRS = frozenset({"__code__", "co_code", "co_consts", "co_names", "getsource", "getsourcelines", "findsource"})
_FORBIDDEN_REPRO_IMPORTS = frozenset({"inspect", "dis", "ast", "linecache", "tokenize"})


def _check_repro_ast_hygiene(repro_code: str) -> Optional[str]:
    """Reject non-behavioral source-introspection tricks in audit_code_repro scripts."""
    try:
        tree = ast.parse(repro_code)
    except SyntaxError as exc:
        return f"repro_syntax_error: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _FORBIDDEN_REPRO_IMPORTS:
                    return f"forbidden_introspection_import: {root_mod}"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod in _FORBIDDEN_REPRO_IMPORTS:
                return f"forbidden_introspection_import: {root_mod}"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_REPRO_ATTRS:
                return f"forbidden_introspection_attr: {node.attr}"
    return None


def _extract_code_block(text: str, lang: str) -> Optional[str]:
    pattern = rf"```{lang}\s*\n(.*?)```"
    matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if matches:
        return matches[-1].strip()
    any_m = re.findall(r"```(?:\w*)\s*\n(.*?)```", text, flags=re.DOTALL)
    if any_m:
        return any_m[-1].strip()
    return None


def _extract_all_final_lines(text: str, prefix: str) -> List[str]:
    return [m.strip() for m in re.findall(rf"^\s*{re.escape(prefix)}\s*(.+?)\s*$", text, flags=re.MULTILINE)]


def _extract_last_json(text: str) -> Optional[Any]:
    lines = _extract_all_final_lines(text, "FINAL_JSON:")
    if lines:
        raw = lines[-1].strip("` ")
        try:
            return json.loads(raw)
        except Exception:
            pass
    blk = _extract_code_block(text, "json")
    if blk:
        try:
            return json.loads(blk)
        except Exception:
            pass
    return None


def _run_isolated_python_verdict(
    cand_code: str,
    harness_payload: Dict[str, Any],
    *,
    timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Run candidate code inside deny-default sandbox with hidden tests/references passed ONLY via stdin
    and verdict written with a secret per-run nonce to a private file."""
    nonce = secrets.token_hex(16)
    harness_payload = dict(harness_payload)
    harness_payload["nonce"] = nonce

    wrapper = r"""
import io, json, resource, sys, traceback
from contextlib import redirect_stdout, redirect_stderr

# Fail-closed rlimits
resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))

class _BoundedTextSink:
    def __init__(self, max_chars=32768):
        self._max = max_chars
        self._parts = []
        self._len = 0
        self.truncated = False

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        rem = self._max - self._len
        if rem > 0:
            take = s[:rem]
            self._parts.append(take)
            self._len += len(take)
        if len(s) > max(rem, 0):
            self.truncated = True
        return len(s)

    def flush(self):
        return None

    def getvalue(self):
        return "".join(self._parts)

# Read secret payload from stdin IMMEDIATELY and clear stdin before executing untrusted candidate!
payload = json.loads(sys.stdin.read())
sys.stdin = io.StringIO("")
verdict_path = payload["verdict_path"]
nonce = payload["nonce"]
mode = payload["mode"]

result = {"nonce": nonce, "ok": False, "stage": "init", "exc_type": None, "exc_msg": "", "detail": ""}

try:
    with open("cand.py", "r", encoding="utf-8") as f:
        cand_src = f.read()

    if mode == "unittest":
        ns = {"__name__": "candidate_mod"}
        buf_out, buf_err = _BoundedTextSink(), _BoundedTextSink()
        result["stage"] = "import"
        try:
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                exec(compile(cand_src, "cand.py", "exec"), ns, ns)
        except BaseException as exc:
            result["exc_type"] = type(exc).__name__
            result["exc_msg"] = str(exc)[:300]
            result["detail"] = f"candidate_import_failed: {type(exc).__name__}: {exc}"
        else:
            result["stage"] = "hidden_tests"
            try:
                exec(compile(payload["test_code"], "<hidden_tests>", "exec"), ns, ns)
                ns["run_tests"]()
                result["ok"] = True
                result["detail"] = "all_hidden_tests_passed"
            except BaseException as exc:
                result["exc_type"] = type(exc).__name__
                result["exc_msg"] = str(exc)[:300]
                result["detail"] = traceback.format_exc()[-500:]

    elif mode == "repro_single":
        # Separate subprocess per variant (either buggy OR fixed, NEVER both in same process!)
        ns = {"__name__": "target_mod"}
        exec(compile(payload["target_code"], "<target>", "exec"), ns, ns)
        buf_out, buf_err = _BoundedTextSink(), _BoundedTextSink()
        result["stage"] = "import"
        try:
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                exec(compile(cand_src, "repro.py", "exec"), ns, ns)
        except BaseException as exc:
            result["exc_type"] = type(exc).__name__
            result["exc_msg"] = str(exc)[:300]
            result["detail"] = f"repro_import_failed: {type(exc).__name__}: {exc}"
        else:
            if "verify_bug" not in ns or not callable(ns["verify_bug"]):
                result["stage"] = "missing_fn"
                result["exc_type"] = "MissingFunction"
                result["detail"] = "verify_bug() not defined"
            else:
                result["stage"] = "verify_bug"
                try:
                    with redirect_stdout(buf_out), redirect_stderr(buf_err):
                        ns["verify_bug"]()
                    result["ok"] = True
                    result["detail"] = "verify_bug_returned_cleanly"
                except AssertionError as exc:
                    tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
                    result["exc_type"] = "AssertionError"
                    result["exc_msg"] = str(exc)[:300]
                    result["detail"] = ("".join(tb_lines).strip() or "AssertionError (no message)")[-400:]
                except BaseException as exc:
                    result["exc_type"] = type(exc).__name__
                    result["exc_msg"] = str(exc)[:300]
                    result["detail"] = f"{type(exc).__name__}: {exc}"[:400]
finally:
    with open(verdict_path, "w", encoding="utf-8") as vf:
        json.dump(result, vf)
"""
    with tempfile.TemporaryDirectory(prefix="qwen4_grade_") as tmpd:
        real_tmp = os.path.realpath(tmpd)
        verdict_file = Path(real_tmp) / f"verdict_{secrets.token_hex(8)}.json"
        harness_payload["verdict_path"] = str(verdict_file)
        (Path(real_tmp) / "cand.py").write_text(cand_code, encoding="utf-8")
        runner = Path(real_tmp) / "_grade_runner.py"
        runner.write_text(wrapper, encoding="utf-8")
        profile = build_deny_default_profile(real_tmp)
        env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": real_tmp, "HOME": real_tmp}
        r = _run_bounded_popen(
            ["sandbox-exec", "-p", profile, "/usr/bin/python3", "-I", str(runner)],
            cwd=real_tmp,
            env=env,
            stdin_data=json.dumps(harness_payload),
            timeout_s=timeout_s + 1.5,
            max_output_bytes=16384,
        )
        if verdict_file.exists():
            try:
                v = json.loads(verdict_file.read_text(encoding="utf-8"))
                if isinstance(v, dict) and v.get("nonce") == nonce:
                    v["timed_out"] = r.timed_out
                    v["output_exceeded"] = r.output_exceeded
                    return v
            except Exception:
                pass
        return {
            "ok": False,
            "exc_type": "Timeout" if r.timed_out else "SandboxFailure",
            "detail": (r.stderr or "missing_nonce_verdict")[:400],
            "timed_out": r.timed_out,
            "output_exceeded": r.output_exceeded,
        }


def grade_response(problem: Dict[str, Any], content: str) -> Dict[str, Any]:
    vtype = problem["verifier"]
    gt = problem.get("ground_truth")

    if not content or not content.strip():
        return {"passed": False, "score": 0.0, "reason": "empty_content", "extracted": None}

    if vtype == "exact_int":
        lines = _extract_all_final_lines(content, "FINAL_ANSWER:")
        if not lines:
            return {"passed": False, "score": 0.0, "reason": "missing_FINAL_ANSWER_line", "extracted": None}
        parsed_vals = []
        for raw in lines:
            cleaned = raw.strip("$`* ").replace(",", "")
            if not re.fullmatch(r"-?\d+", cleaned):
                return {"passed": False, "score": 0.0, "reason": f"invalid_int_format: {raw!r}", "extracted": raw}
            parsed_vals.append(str(int(cleaned)))
        if len(set(parsed_vals)) > 1:
            return {"passed": False, "score": 0.0, "reason": f"conflicting_FINAL_ANSWER: {parsed_vals}", "extracted": parsed_vals}
        val = parsed_vals[-1]
        ok = (val == str(int(str(gt))))
        return {"passed": ok, "score": 1.0 if ok else 0.0, "reason": "exact_match" if ok else f"got {val}, expected {gt}", "extracted": val}

    if vtype == "exact_fraction":
        lines = _extract_all_final_lines(content, "FINAL_ANSWER:")
        if not lines:
            return {"passed": False, "score": 0.0, "reason": "missing_FINAL_ANSWER_line", "extracted": None}
        parsed_fracs = []
        for raw in lines:
            cleaned = raw.strip("$`* ").replace(",", "")
            m_tex = re.fullmatch(r"\\frac\{(-?\d+)\}\{(\d+)\}", cleaned)
            m_sl = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", cleaned)
            m_int = re.fullmatch(r"-?\d+", cleaned)
            try:
                if m_tex:
                    fr = Fraction(int(m_tex.group(1)), int(m_tex.group(2)))
                elif m_sl:
                    fr = Fraction(int(m_sl.group(1)), int(m_sl.group(2)))
                elif m_int:
                    fr = Fraction(int(cleaned), 1)
                else:
                    return {"passed": False, "score": 0.0, "reason": f"invalid_fraction_format: {raw!r}", "extracted": raw}
                parsed_fracs.append(fr)
            except Exception as exc:
                return {"passed": False, "score": 0.0, "reason": f"parse_error: {exc}", "extracted": raw}
        if len(set(parsed_fracs)) > 1:
            return {"passed": False, "score": 0.0, "reason": f"conflicting_FINAL_ANSWER: {[str(x) for x in parsed_fracs]}", "extracted": [str(x) for x in parsed_fracs]}
        got = parsed_fracs[-1]
        exp = Fraction(str(gt))
        ok = (got == exp)
        return {
            "passed": ok,
            "score": 1.0 if ok else 0.0,
            "reason": "exact_match" if ok else f"got {got}, expected {exp}",
            "extracted": f"{got.numerator}/{got.denominator}",
        }

    if vtype == "exact_json":
        obj = _extract_last_json(content)
        if not isinstance(obj, dict):
            return {"passed": False, "score": 0.0, "reason": "missing_or_invalid_FINAL_JSON", "extracted": obj}
        ok = (obj == gt)
        return {"passed": ok, "score": 1.0 if ok else 0.0, "reason": "exact_match" if ok else f"got {obj}, expected {gt}", "extracted": obj}

    if vtype == "python_unittest":
        code = _extract_code_block(content, "python")
        if not code:
            return {"passed": False, "score": 0.0, "reason": "no_python_block", "extracted": None}
        v = _run_isolated_python_verdict(code, {"mode": "unittest", "test_code": problem["test_code"]}, timeout_s=10.0)
        passed = (v.get("ok") is True)
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "reason": v.get("detail", "failed"),
            "extracted": f"<python {len(code)} chars>",
        }

    if vtype == "audit_checklist":
        obj = _extract_last_json(content)
        if not isinstance(obj, dict) or type(obj.get("has_bugs")) is not bool:
            return {"passed": False, "score": 0.0, "reason": "invalid_or_non_bool_has_bugs", "extracted": obj}
        has_bugs = obj["has_bugs"]
        # Inspect ONLY structured JSON payload (not negation prose outside JSON!)
        structured_text = json.dumps(obj, ensure_ascii=False).lower()
        hits = []
        misses = []
        for defect in gt["required_defects"]:
            if any(kw.lower() in structured_text for kw in defect["keywords"]):
                hits.append(defect["id"])
            else:
                misses.append(defect["id"])
        if "exact_bug_labels" in gt:
            bugs = obj.get("bugs")
            ok = (has_bugs and isinstance(bugs, list) and all(isinstance(k, str) for k in bugs)
                  and sorted(bugs) == sorted(gt["exact_bug_labels"]))
            return {"passed": ok, "score": float(ok), "reason": "exact functional defect labels",
                    "extracted": bugs}
        recall = len(hits) / max(len(gt["required_defects"]), 1)
        passed = (has_bugs is True) and (len(hits) >= gt["min_recall_for_pass"])
        return {
            "passed": passed,
            "score": round(recall if has_bugs is True else 0.0, 3),
            "reason": f"has_bugs={has_bugs}, hits={hits}, misses={misses}",
            "extracted": {"has_bugs": has_bugs, "hits": hits, "misses": misses},
        }

    if vtype == "audit_clean_decoy":
        obj = _extract_last_json(content)
        if not isinstance(obj, dict) or type(obj.get("has_bugs")) is not bool:
            return {"passed": False, "score": 0.0, "reason": "invalid_or_non_bool_has_bugs", "extracted": obj}
        hb = obj["has_bugs"]
        bugs = obj.get("bugs")
        if not isinstance(bugs, list):
            return {"passed": False, "score": 0.0, "reason": "bugs_field_must_be_list", "extracted": obj}
        bc = obj.get("bug_count", 0)
        passed = (hb is False) and (len(bugs) == 0) and (type(bc) is int and bc == 0)
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "reason": "clean_decoy_correctly_accepted" if passed else f"false_positive: has_bugs={hb}, n_bugs={len(bugs)}, bug_count={bc}",
            "extracted": {"has_bugs": hb, "n_bugs": len(bugs), "bug_count": bc},
        }

    if vtype == "audit_code_repro":
        obj = _extract_last_json(content)
        if not isinstance(obj, dict) or type(obj.get("has_bugs")) is not bool:
            return {"passed": False, "score": 0.0, "reason": "invalid_or_non_bool_has_bugs", "extracted": obj}
        has_bugs = obj["has_bugs"]
        repro_code = _extract_code_block(content, "python")
        if not repro_code:
            return {"passed": False, "score": 0.0, "reason": "missing_python_repro_script", "extracted": {"has_bugs": has_bugs}}
        hygiene_err = _check_repro_ast_hygiene(repro_code)
        if hygiene_err:
            return {"passed": False, "score": 0.0, "reason": hygiene_err, "extracted": {"has_bugs": has_bugs}}
        # Run buggy & fixed in TWO COMPLETELY SEPARATE sandboxed processes (zero cross-visibility!)
        v_bug = _run_isolated_python_verdict(repro_code, {"mode": "repro_single", "target_code": gt["buggy_code"]}, timeout_s=8.0)
        v_fix = _run_isolated_python_verdict(repro_code, {"mode": "repro_single", "target_code": gt["fixed_code"]}, timeout_s=8.0)
        # Require SPECIFICALLY AssertionError raised INSIDE verify_bug() on buggy (NOT import-time, NOT SystemExit/crash!)
        # AND clean return from verify_bug() on fixed!
        bug_asserted = (
            (v_bug.get("ok") is False)
            and (v_bug.get("stage") == "verify_bug")
            and (v_bug.get("exc_type") == "AssertionError")
            and bool((v_bug.get("detail") or "").strip())
            and ("repro.py" in (v_bug.get("detail") or ""))
        )
        fixed_passed = (v_fix.get("ok") is True) and (v_fix.get("stage") == "verify_bug")
        passed = (has_bugs is True) and bug_asserted and fixed_passed
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "reason": (
                "repro_verified_assertion_on_buggy_clean_on_fixed"
                if passed
                else f"has_bugs={has_bugs}, buggy_stage={v_bug.get('stage')}, buggy_exc={v_bug.get('exc_type')} ({v_bug.get('detail','')[:120]}), fixed_ok={fixed_passed} (stage={v_fix.get('stage')}, {v_fix.get('detail','')[:120]})"
            ),
            "extracted": {
                "has_bugs": has_bugs,
                "buggy_stage": v_bug.get("stage"),
                "buggy_exc": v_bug.get("exc_type"),
                "fixed_ok": fixed_passed,
            },
        }

    if vtype == "html_svg_validator":
        html = _extract_code_block(content, "html")
        if not html and "<html" in content.lower():
            html = content
        if not html:
            return {"passed": False, "score": 0.0, "reason": "no_html_block", "extracted": None}
        v = validate_html_svg(
            html,
            required_ids=gt["required_ids"],
            required_substrings=gt["required_substrings"],
            forbidden_substrings=gt["forbidden_substrings"],
        )
        return {
            "passed": v["passed"],
            "score": v["score"],
            "reason": "all_structural_xml_js_and_runtime_checks_passed" if v["passed"] else f"failed={v['failed']} details={str(v['details'])[:240]}",
            "extracted": {"html_len": len(html), "checks": v["checks"], "runtime_sim": v["details"].get("runtime_sim")},
        }

    if vtype == "rubric_blind":
        return {
            "passed": None,
            "score": None,
            "reason": "pending_blind_review",
            "extracted": {"char_len": len(content), "word_count": len(content.split())},
        }

    raise ValueError(f"Unknown verifier: {vtype}")


def regrade_jsonl_versioned(
    raw_jsonl_path: Path,
    problems_by_id: Dict[str, Dict[str, Any]],
    *,
    grader_version: str = "v2",
    out_path: Optional[Path] = None,
) -> Path:
    """Re-grade an existing immutable JSONL experiment log into a NEW versioned file (A4).

    Never overwrites raw_jsonl_path; preserves the original grade under `original_grade` and writes
    the new grade under `grade` with `grader_version` and `regraded_at` metadata.
    """
    src = Path(raw_jsonl_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Raw JSONL not found: {src}")
    dst = Path(out_path).resolve() if out_path else src.with_name(f"{src.stem}.regraded_{grader_version}{src.suffix}")
    if dst == src:
        raise RuntimeError("IMMUTABILITY REFUSAL: regrade output path must NOT overwrite raw_jsonl_path")

    now_iso = datetime.datetime.now().isoformat(timespec="seconds")
    out_lines: List[str] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        pid = rec.get("id")
        if pid not in problems_by_id:
            raise KeyError(f"Problem id {pid!r} not found in problems_by_id")
        new_grade = grade_response(problems_by_id[pid], rec.get("content_text", ""))
        rec_out = dict(rec)
        rec_out["original_grade"] = rec.get("grade")
        rec_out["grade"] = new_grade
        rec_out["grader_version"] = grader_version
        rec_out["regraded_at"] = now_iso
        rec_out["regraded_from"] = src.name
        out_lines.append(json.dumps(rec_out, ensure_ascii=False))

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return dst
