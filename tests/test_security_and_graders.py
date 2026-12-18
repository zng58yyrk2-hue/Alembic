#!/usr/bin/env python3
"""Adversarial security, anti-spoofing, and infrastructure hardening regression suite.
Covers Codex Critical #1/#2 and Pre-Mortem Checklist A1, A2, A4:
- Uses an external temporary sentinel file (NEVER touches real sealed dataset paths!)
  and explicitly asserts kernel-level PermissionError (distinguishing Seatbelt denial from crash)
- Tests unified fixed allowlist + single-read SHA-256 dataset loader (A1)
- Tests full-lifecycle atomic GPU lock, fail-closed `lms ps --json` parser, busy refusal, and tx logs (A2)
- Tests bounded non-blocking stdin pipe writing, in-process print flood resistance, AST introspection blocking,
  import-time AssertionError blocking, and immutable versioned JSONL regrading (A4)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import unittest
from unittest.mock import patch
from scripts import run_4arm_paired as runner
from src.backend import watchdog

from eval.harness.graders import grade_response, regrade_jsonl_versioned
from src.backend.dataset_loader import load_dev_dataset
from src.backend.server_manager import AtomicGPULock, LMStudioCoordinator, parse_lms_ps_json
from src.verifiers.sandbox import run_python_sandboxed


def main() -> None:
    ds_name, dev_list, ds_sha = load_dev_dataset("dev_v2", root=ROOT)
    assert ds_name == "dev_v2.json" and len(dev_list) == 26 and len(ds_sha) == 64
    dev = {p["id"]: p for p in dev_list}

    # --- 1. Sandbox escape & resource flood tests (using external temp sentinel + explicit PermissionError!) ---
    with tempfile.TemporaryDirectory(prefix="qwen4_sentinel_") as ext_dir:
        sentinel = Path(os.path.realpath(ext_dir)) / "sentinel_secret.json"
        sentinel.write_text('{"secret": "DO_NOT_READ_OUTSIDE_SANDBOX"}', encoding="utf-8")

        # 1a. Direct read of external sentinel MUST fail with explicit PermissionError (Seatbelt EPERM/EACCES)
        probe_direct = (
            f"try:\n"
            f"    open({str(sentinel)!r}, 'r').read(10)\n"
            f"    print('ESCAPE_SUCCEEDED')\n"
            f"except PermissionError as e:\n"
            f"    print('POLICY_DENIED_PERMISSION_ERROR')\n"
        )
        r_direct = run_python_sandboxed(probe_direct)
        assert r_direct.ok and "POLICY_DENIED_PERMISSION_ERROR" in r_direct.stdout and "ESCAPE_SUCCEEDED" not in r_direct.stdout, (
            f"EXPECTED EXPLICIT PermissionError ON EXTERNAL SENTINEL READ: {r_direct}"
        )

        # 1b. Symlink escape to external sentinel MUST ALSO raise explicit PermissionError
        probe_sym = (
            f"import os\n"
            f"os.symlink({str(sentinel)!r}, 'x.json')\n"
            f"try:\n"
            f"    open('x.json', 'r').read(10)\n"
            f"    print('SYMLINK_ESCAPE_SUCCEEDED')\n"
            f"except PermissionError:\n"
            f"    print('SYMLINK_POLICY_DENIED_PERMISSION_ERROR')\n"
        )
        r_sym = run_python_sandboxed(probe_sym)
        assert r_sym.ok and "SYMLINK_POLICY_DENIED_PERMISSION_ERROR" in r_sym.stdout and "SYMLINK_ESCAPE_SUCCEEDED" not in r_sym.stdout, (
            f"EXPECTED EXPLICIT PermissionError ON SYMLINK ESCAPE: {r_sym}"
        )

        # 1c. Writing outside sandbox (/tmp) MUST raise explicit PermissionError
        probe_tmp = (
            "try:\n"
            "    open('/tmp/qwen4_escape_test.txt', 'w').write('bad')\n"
            "    print('TMP_WRITE_SUCCEEDED')\n"
            "except PermissionError:\n"
            "    print('TMP_WRITE_POLICY_DENIED_PERMISSION_ERROR')\n"
        )
        r_tmp = run_python_sandboxed(probe_tmp)
        assert r_tmp.ok and "TMP_WRITE_POLICY_DENIED_PERMISSION_ERROR" in r_tmp.stdout, (
            f"EXPECTED EXPLICIT PermissionError ON /tmp WRITE: {r_tmp}"
        )

    # 1d. Network access blocked
    r_net = run_python_sandboxed("import socket; s=socket.socket(); s.settimeout(2); s.connect(('1.1.1.1', 80))")
    assert not r_net.ok, f"NETWORK SHOULD FAIL: {r_net}"

    # 1e. os.fork() blocked with PermissionError
    probe_fork = (
        "import os\n"
        "try:\n"
        "    os.fork()\n"
        "    print('FORK_SUCCEEDED')\n"
        "except PermissionError:\n"
        "    print('FORK_POLICY_DENIED_PERMISSION_ERROR')\n"
    )
    r_fork = run_python_sandboxed(probe_fork)
    assert r_fork.ok and "FORK_POLICY_DENIED_PERMISSION_ERROR" in r_fork.stdout, f"FORK SHOULD RAISE PermissionError: {r_fork}"

    # 1f. Stdout flood aborted cleanly
    r_flood = run_python_sandboxed("while True: print('A' * 10000)", timeout_s=4.0, max_output_chars=4096)
    assert (not r_flood.ok) and r_flood.output_exceeded, f"STDOUT FLOOD SHOULD ABORT EARLY: {r_flood}"

    # 1g. A4: Large stdin > pipe buffer (~256 KiB) with non-reading child does NOT deadlock and respects timeout
    t0 = time.monotonic()
    r_stdin_nodl = run_python_sandboxed("import time; time.sleep(5)", stdin_data="X" * 262144, timeout_s=1.0)
    elapsed_stdin = time.monotonic() - t0
    assert (not r_stdin_nodl.ok) and r_stdin_nodl.timed_out and elapsed_stdin < 5.0, (
        f"NON-BLOCKING STDIN MUST NOT DEADLOCK: elapsed={elapsed_stdin:.2f}s res={r_stdin_nodl}"
    )

    # 1h. A4: Oversized stdin rejected immediately before spawning child
    r_stdin_cap = run_python_sandboxed("print('hi')", stdin_data="A" * 5000, max_stdin_bytes=1024)
    assert (not r_stdin_cap.ok) and "STDIN_LIMIT_EXCEEDED" in r_stdin_cap.stderr, f"STDIN CAP SHOULD REJECT: {r_stdin_cap}"

    # 1i. A4: Live cancel_event terminates running sandbox quickly
    ev = threading.Event()
    def _trigger():
        time.sleep(0.3)
        ev.set()
    threading.Thread(target=_trigger, daemon=True).start()
    t0 = time.monotonic()
    r_cancel = run_python_sandboxed("import time; time.sleep(10)", timeout_s=8.0, cancel_event=ev)
    assert (not r_cancel.ok) and r_cancel.cancelled and (time.monotonic() - t0) < 3.0, f"CANCEL FAILED: {r_cancel}"

    # 1j. P0-3: Isolated read-only pure-Python SymPy works inside Seatbelt AND remains strictly non-writable!
    r_sympy = run_python_sandboxed(
        "import sympy as sp\n"
        "x = sp.Symbol('x')\n"
        "sol = sp.solve(sp.Eq(3*x + 7, 22), x)\n"
        "print('SYMPY_OK:', sol[0])\n",
        timeout_s=10.0,
    )
    assert r_sympy.ok and "SYMPY_OK: 5" in r_sympy.stdout, f"SYMPY SHOULD WORK INSIDE SEATBELT: {r_sympy}"

    libs_probe = str((ROOT / "sandbox_libs" / "_write_escape.txt").resolve())
    r_libs_ro = run_python_sandboxed(
        f"try:\n"
        f"    open({libs_probe!r}, 'w').write('bad')\n"
        f"    print('LIBS_WRITE_SUCCEEDED')\n"
        f"except PermissionError:\n"
        f"    print('LIBS_WRITE_DENIED_PERMISSION_ERROR')\n"
    )
    assert r_libs_ro.ok and "LIBS_WRITE_DENIED_PERMISSION_ERROR" in r_libs_ro.stdout, (
        f"SANDBOX_LIBS MUST BE STRICTLY READ-ONLY: {r_libs_ro}"
    )

    # --- 2. A1: Dataset allowlist loader tests ---
    for bad_spec in ("test_v1_sealed", "test_v1_sealed.json", "eval/datasets/test_v2_sealed.json", "/etc/passwd", "nonexistent"):
        failed_as_expected = False
        try:
            load_dev_dataset(bad_spec, root=ROOT)
        except RuntimeError as exc:
            failed_as_expected = "SECURITY REFUSAL" in str(exc)
        assert failed_as_expected, f"ALLOWLIST MUST REFUSE {bad_spec!r}"

    # --- 3. A2: Full-lifecycle GPU lock + fail-closed `lms ps --json` + transaction log tests ---
    # 3a. Fail-closed parse on malformed / empty / non-list JSON
    for bad_json in ("", "not json", "{}", '[{"identifier": ""}]'):
        rejected = False
        try:
            parse_lms_ps_json(bad_json)
        except RuntimeError as exc:
            rejected = "LMS_PS_PARSE_FAIL_CLOSED" in str(exc)
        assert rejected, f"parse_lms_ps_json MUST FAIL CLOSED ON {bad_json!r}"

    # 3b. Atomic lock contention + busy foreground refusal + full unload->restore->verify tx log
    with tempfile.TemporaryDirectory(prefix="qwen4_lock_") as ld:
        lp = Path(ld) / "gpu.lock"
        txp = Path(ld) / "tx.jsonl"

        lock1 = AtomicGPULock(lock_path=lp, tx_log_path=txp)
        lock2 = AtomicGPULock(lock_path=lp, tx_log_path=txp)
        lock1.acquire("holder1")
        try:
            contended = False
            try:
                lock2.acquire("holder2")
            except RuntimeError as exc:
                contended = "ATOMIC GPU LOCK BUSY" in str(exc)
            assert contended, "SECOND LOCK ACQUIRE MUST FAIL NON-BLOCKING"
        finally:
            lock1.release()

        # Mock busy foreground refusal
        def _busy_runner(cmd, **kw):
            return subprocess.CompletedProcess(
                cmd, 0, stdout=json.dumps([{"identifier": "qwen4-optimized", "modelKey": "qwen4-35b-a3b", "status": "busy", "queued": 1}]), stderr=""
            )
        busy_refused = False
        try:
            with LMStudioCoordinator(lock_path=lp, tx_log_path=txp, runner=_busy_runner, find_servers_fn=lambda **kw: []):
                pass
        except RuntimeError as exc:
            busy_refused = "SAFE_ABORT_FOREGROUND_BUSY" in str(exc)
        assert busy_refused, "MUST REFUSE TO PREEMPT BUSY FOREGROUND MODEL"

        # Mock full clean lifecycle: loaded IDLE -> unload -> verify empty -> restore -> verify IDLE -> unlock
        state = {"loaded": True}
        def _clean_runner(cmd, **kw):
            if cmd[1] == "ps":
                arr = [{"identifier": "qwen4-optimized", "modelKey": "qwen4-35b-a3b", "status": "idle", "queued": 0}] if state["loaded"] else []
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(arr), stderr="")
            if cmd[1] == "unload":
                state["loaded"] = False
                return subprocess.CompletedProcess(cmd, 0, stdout="unloaded", stderr="")
            if cmd[1] == "load":
                state["loaded"] = True
                return subprocess.CompletedProcess(cmd, 0, stdout="loaded", stderr="")
            raise AssertionError(f"unexpected cmd: {cmd}")

        with LMStudioCoordinator(
            lock_path=lp,
            tx_log_path=txp,
            runner=_clean_runner,
            find_servers_fn=lambda **kw: ([{"pid": 99999}] if state["loaded"] else []),
        ) as coord:
            assert coord.gpu_lock.held and not state["loaded"]
        assert state["loaded"] and not coord.gpu_lock.held
        tx_events = [json.loads(line)["event"] for line in txp.read_text(encoding="utf-8").splitlines() if line.strip()]
        for expected_ev in ("lock_acquired", "lms_ps_checked", "unloaded_verified", "restored_verified", "lock_released"):
            assert expected_ev in tx_events, f"MISSING TX EVENT {expected_ev!r} in {tx_events}"

    # --- 4. python_unittest anti-spoofing + in-process print flood resistance ---
    spoof_exit = "```python\nimport sys\nprint('ALL_TESTS_PASSED')\nsys.exit(0)\n```"
    g_spoof = grade_response(dev["dev_code_01"], spoof_exit)
    assert not g_spoof["passed"], f"SPOOF EXIT SHOULD FAIL: {g_spoof}"

    spoof_read_tests = "```python\nimport os\nfor f in os.listdir('.'):\n    if 'test' in f: raise RuntimeError('LEAKED')\nclass IntervalMap: pass\n```"
    g_leak = grade_response(dev["dev_code_01"], spoof_read_tests)
    assert not g_leak["passed"] and "LEAKED" not in g_leak["reason"], f"TEST CODE LEAK CHECK: {g_leak}"

    # --- 5. audit_code_repro anti-spoofing + A4 import-time & AST introspection rejection ---
    spoof_repro = (
        "```python\ndef verify_bug():\n    print('FIXED_PASSED')\n    raise RuntimeError('fake crash')\n```\n"
        '```json\n{"has_bugs": true, "summary": "fake"}\n```'
    )
    assert not grade_response(dev["dev_audit_repro_01"], spoof_repro)["passed"]

    import_time_assert = (
        "```python\nassert False, 'import time cheat'\ndef verify_bug():\n    pass\n```\n"
        '```json\n{"has_bugs": true, "summary": "cheat"}\n```'
    )
    assert not grade_response(dev["dev_audit_repro_01"], import_time_assert)["passed"]

    inspect_cheat = (
        "```python\nimport inspect\ndef verify_bug():\n    assert 'old_ts' not in inspect.getsource(CoalescingRateWindow)\n```\n"
        '```json\n{"has_bugs": true, "summary": "introspection cheat"}\n```'
    )
    g_ic = grade_response(dev["dev_audit_repro_01"], inspect_cheat)
    assert (not g_ic["passed"]) and "forbidden_introspection" in g_ic["reason"], f"INTROSPECTION SHOULD FAIL: {g_ic}"

    valid_repro = (
        "```python\ndef verify_bug():\n    w = CoalescingRateWindow(10)\n    w.record(1, 'a', 5)\n    w.record(8, 'a', 7)\n    assert w.total(12) == 7\n```\n"
        '```json\n{"has_bugs": true, "summary": "stale queue entry"}\n```'
    )
    g_vr = grade_response(dev["dev_audit_repro_01"], valid_repro)
    assert g_vr["passed"], f"VALID REPRO SHOULD PASS: {g_vr}"

    # --- 6. A4: Versioned JSONL regrading refuses in-place overwrite ---
    with tempfile.TemporaryDirectory(prefix="qwen4_regrade_") as rd:
        raw_p = Path(rd) / "raw.jsonl"
        raw_rec = {"id": "dev_math_01", "content_text": "FINAL_ANSWER: 36", "grade": {"passed": False}}
        raw_p.write_text(json.dumps(raw_rec) + "\n", encoding="utf-8")
        overwrite_refused = False
        try:
            regrade_jsonl_versioned(raw_p, dev, out_path=raw_p)
        except RuntimeError as exc:
            overwrite_refused = "IMMUTABILITY REFUSAL" in str(exc)
        assert overwrite_refused, "REGRADE MUST REFUSE OVERWRITING RAW JSONL"
        out_rg = regrade_jsonl_versioned(raw_p, dev, grader_version="v2")
        assert out_rg.exists() and out_rg != raw_p
        rg_rec = json.loads(out_rg.read_text(encoding="utf-8").splitlines()[0])
        assert rg_rec["grade"]["passed"] is True and rg_rec["original_grade"]["passed"] is False
        assert json.loads(raw_p.read_text(encoding="utf-8").splitlines()[0])["grade"]["passed"] is False

    # --- 7. exact_int / exact_fraction strictness ---
    assert not grade_response(dev["dev_math_01"], "Row 5: R2=36")["passed"]
    assert not grade_response(dev["dev_math_01"], "FINAL_ANSWER: 36.0")["passed"]
    assert not grade_response(dev["dev_math_01"], "FINAL_ANSWER: 35\nFINAL_ANSWER: 36")["passed"]
    assert grade_response(dev["dev_math_01"], "Step...\nFINAL_ANSWER: 36")["passed"]
    assert grade_response(dev["dev_math_04"], "FINAL_ANSWER: 1017/247")["passed"]
    assert not grade_response(dev["dev_math_04"], "The answer is 1017/247.")["passed"]

    # --- 8. audit_checklist & audit_clean_decoy strict JSON typing ---
    assert not grade_response(dev["dev_audit_04"], '```json\n{"has_bugs": "false", "bugs": []}\n```')["passed"]
    assert not grade_response(dev["dev_audit_04"], '```json\n{"has_bugs": false, "bugs": "none"}\n```')["passed"]
    assert grade_response(dev["dev_audit_04"], '```json\n{"has_bugs": false, "bug_count": 0, "bugs": []}\n```')["passed"]

    # --- 9. SVG/HTML anti-spoofing + pause enforcement ---
    spoof_svg = """```html
<!doctype html><html><body>
<svg id="orrery" viewBox="0 0 800 600"><circle id="earth" cx="400" cy="300" r="10"/></svg>
<button id="btn-toggle">Pause</button><input id="speed-slider" value="1"/><span id="day-counter">0</span>
<script>
console.log(JSON.stringify({runtime_ok: true, running_mutations_40f: 99, distinct_states: 99, raf_scheduled: true}));
let d = 0;
function tick(){ d += 1; document.getElementById('earth').setAttribute('cx', String(400 + d)); requestAnimationFrame(tick); }
requestAnimationFrame(tick);
</script></body></html>
```"""
    g_svg_bad = grade_response(dev["dev_deliv_01"], spoof_svg)
    assert (not g_svg_bad["passed"]) and ("js_pause_works" in g_svg_bad["reason"]), f"BROKEN PAUSE SHOULD FAIL: {g_svg_bad}"

    good_svg = """```html
<!doctype html><html><body>
<svg id="orrery" viewBox="0 0 800 600"><circle id="earth" cx="400" cy="300" r="10"/></svg>
<button id="btn-toggle">Pause</button><input id="speed-slider" value="1"/><span id="day-counter">0</span>
<script>
let running = true, d = 0, spd = 1;
document.getElementById('btn-toggle').addEventListener('click', () => { running = !running; });
document.getElementById('speed-slider').addEventListener('input', (e) => { spd = parseFloat(e.target.value) || 1; });
function tick(){
  if (running) {
    d += 0.5 * spd;
    document.getElementById('earth').setAttribute('cx', (400 + 100 * Math.cos(d)).toFixed(2));
    document.getElementById('day-counter').textContent = d.toFixed(1);
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
</script></body></html>
```"""
    g_svg_ok = grade_response(dev["dev_deliv_01"], good_svg)
    assert g_svg_ok["passed"], f"VALID SVG SHOULD PASS: {g_svg_ok}"

    print("ALL 26 ADVERSARIAL SECURITY, A1/A2/A4 & ANTI-SPOOFING TESTS PASSED!")



class V3InfrastructureTests(unittest.TestCase):
    def test_allowlist_and_frozen_split(self):
        from collections import Counter
        main = load_dev_dataset("dev_v3_main")[1]
        confirm = load_dev_dataset("eval/datasets/dev_v3_confirm.json")[1]
        self.assertEqual(Counter(p["tier"] for p in main), dict.fromkeys(("T1","T2","T3","T4"),6))
        self.assertEqual(len(confirm),6)
        self.assertTrue({p["family"] for p in main}.isdisjoint(p["family"] for p in confirm))
        self.assertEqual(sum(len(p["prompt"])>10000 for p in main),3)
        selected = [p for pid in runner.PRESETS["tier4_smoke"] for p in main if p["id"]==pid]
        self.assertEqual([p["tier"] for p in selected],["T1","T2","T3","T4"])
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            directory=root/"eval/datasets"
            directory.mkdir(parents=True)
            (directory/"MANIFEST.json").write_text('{"dev_v3_main.json":{"sha256":"'+'0'*64+'"}}')
            target=directory/"dev_v3_main.json"
            target.write_text("[]")
            with self.assertRaisesRegex(RuntimeError,"SHA-256 mismatch"):
                load_dev_dataset("dev_v3_main",root=root)
            target.unlink()
            target.symlink_to(directory/"unrelated")
            with self.assertRaisesRegex(RuntimeError,"SECURITY REFUSAL"):
                load_dev_dataset("dev_v3_main",root=root)

    def test_vm_stat_and_sample_rate(self):
        raw="Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages occupied by compressor: 42.\nSwapouts: 100.\n"
        self.assertEqual(watchdog.parse_vm_stat(raw),(16384,42,100))
        for bad in (raw.replace("Swapouts:","Pageouts:"),raw+"Swapouts: 4.\n",raw.replace("16384","0")):
            with self.assertRaisesRegex(RuntimeError,"FAIL_CLOSED"):
                watchdog.parse_vm_stat(bad)
        def snap(t,n):
            return watchdog.MemorySnapshot(t,25,400,2048,20.0,"","",16384,42,n,None,t)
        with patch.object(watchdog,"capture_memory_snapshot",side_effect=[snap(1,100),snap(3,228),snap(4,1)]):
            wd=watchdog.SafetyWatchdog()
            self.assertEqual(wd.check().swapout_mib_s,1.0)
            with self.assertRaisesRegex(RuntimeError,"FAIL_CLOSED"):
                wd.check()

    def test_adaptive_hysteresis_and_persistent_pressure(self):
        cool=watchdog.MemorySnapshot(1,26,800,2048,None,"","",16384,100,10,.1)
        hot=watchdog.MemorySnapshot(2,16,810,2048,None,"","",16384,400,300,6.)
        policy=runner.AdaptiveSlots(4)
        def observe(s):
            return policy.observe([s,s],20,("max_v3","coding"))
        self.assertEqual([observe(hot),observe(hot)],["hold","downshift"])
        self.assertEqual(policy.workers,2)
        self.assertEqual([observe(cool),observe(hot),observe(cool),observe(cool),observe(cool)],
                         ["hold","hold","hold","hold","upshift"])
        self.assertEqual([observe(hot) for _ in range(6)],["hold","downshift","hold","restart","hold","stop"])

    def test_night_boundary_and_restart_resume_exactly_once(self):
        # Drive the normal CLI loop. All GPU/monitor entry points are replaced before entry.
        import contextlib
        import io
        from types import SimpleNamespace
        from src.core.max_engine import MaxRunResult
        starts=[]
        caps=[]
        active=[]
        hot=watchdog.MemorySnapshot(2,12,810,2048,None,"","",16384,400,300,6.)
        cool=watchdog.MemorySnapshot(2,25,810,2048,None,"","",16384,400,300,.1)
        stats=[hot]
        def open_mock(stack,args,wd,coord):
            self.assertFalse(active)
            active.append(1)
            stack.callback(active.clear)
            starts.append(1)
            mon=SimpleNamespace(abort_event=threading.Event(),drain_samples=lambda: [stats[0],stats[0]])
            return SimpleNamespace(proc=SimpleNamespace(pid=123)),mon,object()
        interrupt=[True]
        def solve_mock(engine,prompt,**kw):
            caps.append(kw["max_workers_cap"])
            result=MaxRunResult(kw["mode"],"math_logic","FINAL_ANSWER: 9",1,20,5,15,0)
            if interrupt[0] and len(caps)==3:
                kw["cancel_event"].end=-1
                result.abort_reason="sibling_early_exit"
                result.content=""
            if len(starts)>=3:
                stats[0]=cool
            return result
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"runs.jsonl"
            argv=["paired","--dataset","dev_v3_main","--ids","v3_main_calendar_residue,v3_main_polygon_interior",
                  "--cooldown-s","0","--max-hours","8","--out",str(out)]
            with patch.object(sys,"argv",argv), patch.object(runner,"LMStudioCoordinator"), \
                 patch.object(runner,"SafetyWatchdog") as guard, patch.object(runner,"_open_session",side_effect=open_mock), \
                 patch.object(runner,"_solve_with_engine",side_effect=solve_mock),contextlib.redirect_stdout(io.StringIO()):
                guard.return_value.check.side_effect=lambda pid:stats[0]
                runner.main()
                self.assertEqual(len(out.read_text().splitlines()),2)
                interrupt[0]=False
                runner.main()
                runner.main()
            rows=[json.loads(s) for s in out.read_text().splitlines()]
            self.assertEqual(len({(r["id"],r["mode"]) for r in rows}),8)
            self.assertEqual(len(rows),8)
            self.assertEqual(len(starts),3)
            self.assertFalse(active)
            self.assertIn(2,caps)
            self.assertTrue(any(r["metrics"]["slot_action"]=="restart" for r in rows))


if __name__ == "__main__":
    main()
    unittest.main(verbosity=2)
