"""Phase 0 (V7 Ultra Harness): runtime config, orphaned-server reclaim, crash-safe LM Studio restore,
and the guard process that stops llama-server when its owner dies."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend import config, server_manager  # noqa: E402


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); ps reports it as Z.
    state = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def _fake_server(tmp, port):
    """A harmless process whose command line looks like `.../llama-server --port N ...`."""
    exe = Path(tmp) / "llama-server"
    exe.write_text("#!/usr/bin/python3\nimport time\ntime.sleep(120)\n", encoding="utf-8")
    exe.chmod(0o755)
    return subprocess.Popen([str(exe), "--port", str(port), "--model", "Qwen4-35B-A3B-fake"],
                            start_new_session=True)


class RuntimeConfigTests(unittest.TestCase):
    def test_vision_projector_prefers_f16_next_to_the_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            self.assertEqual(config.default_mmproj(model).name, "mmproj-F32.gguf")
            (Path(tmp) / "mmproj-F16.gguf").write_bytes(b"x")
            self.assertEqual(config.default_mmproj(model).name, "mmproj-F16.gguf")

    def test_defaults_match_benchmark_substrate(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config.load_runtime_config(Path(tmp) / "missing.json")
        self.assertEqual(cfg, config.DEFAULTS)
        paths = config.resolved_paths(cfg)
        self.assertTrue(str(paths["llama_server_bin"]).endswith(
            "llama.cpp-mac-arm64-apple-metal-advsimd-2.86.1/llama-server"))
        self.assertEqual(paths["model_path"].name, "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
        self.assertEqual(paths["mmproj_path"], config.default_mmproj(paths["model_path"]))
        self.assertEqual(paths["draft_model_path"], ROOT / "models" / "dflash2-Qwen4-35B-A3B-Q4_K_M.gguf")
        self.assertEqual(server_manager.LLAMA_SERVER_BIN, paths["llama_server_bin"])
        self.assertEqual(server_manager.MODEL_PATH, paths["model_path"])
        self.assertEqual(server_manager.DRAFT_MODEL_PATH, paths["draft_model_path"])

    def test_example_file_lists_exactly_the_defaults(self):
        data = json.loads((ROOT / "configs" / "runtime.example.json").read_text(encoding="utf-8"))
        data.pop("_comment")
        self.assertEqual(data, config.DEFAULTS)

    def test_override_and_fail_closed_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.local.json"
            path.write_text(json.dumps({"model_path": "/models/other.gguf", "mmproj_path": "/models/eyes.gguf"}))
            paths = config.resolved_paths(config.load_runtime_config(path))
            self.assertEqual(paths["model_path"], Path("/models/other.gguf"))
            self.assertEqual(paths["mmproj_path"], Path("/models/eyes.gguf"))
            with patch.dict(os.environ, {config.CONFIG_ENV: str(path)}):
                self.assertEqual(config.load_runtime_config()["model_path"], "/models/other.gguf")
            for bad in ({"modle_path": "/typo"}, {"model_path": 3}, ["not", "an", "object"]):
                path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(RuntimeError, "RUNTIME_CONFIG_INVALID"):
                    config.load_runtime_config(path)
            path.write_text("{broken")
            with self.assertRaisesRegex(RuntimeError, "RUNTIME_CONFIG_INVALID"):
                config.load_runtime_config(path)

    def test_vision_command_uses_configured_projector(self):
        with patch.object(server_manager, "_pick_free_port", return_value=15123), \
                patch.object(server_manager, "MMPROJ_PATH", Path("/models/eyes.gguf")):
            cmd = server_manager.IsolatedLlamaServer(watchdog=object(), vision_enabled=True).build_cmd()
        self.assertEqual(cmd[cmd.index("--mmproj") + 1], "/models/eyes.gguf")

    def test_speculative_prio_slot_save_and_verbosity_flags(self):
        with patch.object(server_manager, "_pick_free_port", return_value=15124), \
                patch.object(server_manager, "DRAFT_MODEL_PATH", Path("/models/dflash2.gguf")):
            plain = server_manager.IsolatedLlamaServer(watchdog=object()).build_cmd()
            self.assertNotIn("--spec-type", plain)
            self.assertNotIn("--spec-draft-model", plain)
            self.assertNotIn("--spec-draft-ngl", plain)
            self.assertNotIn("--prio", plain)
            self.assertIn("--no-cache-idle-slots", plain)
            self.assertEqual(plain[plain.index("--checkpoint-min-step") + 1], "4096")

            opt_in_idle = server_manager.IsolatedLlamaServer(
                watchdog=object(), cache_idle_slots=True, checkpoint_min_step=8192
            ).build_cmd()
            self.assertNotIn("--no-cache-idle-slots", opt_in_idle)
            self.assertEqual(opt_in_idle[opt_in_idle.index("--checkpoint-min-step") + 1], "8192")

            mtp = server_manager.IsolatedLlamaServer(
                watchdog=object(), spec_type="draft-mtp", spec_draft_n_max=2, prio=2, log_verbosity=4
            ).build_cmd()
            self.assertEqual(mtp[mtp.index("--spec-type") + 1], "draft-mtp")
            self.assertEqual(mtp[mtp.index("--spec-draft-n-max") + 1], "2")
            self.assertNotIn("--spec-draft-model", mtp)
            self.assertNotIn("--spec-draft-ngl", mtp)
            self.assertEqual(mtp[mtp.index("--prio") + 1], "2")
            self.assertEqual(mtp[mtp.index("--prio-batch") + 1], "2")
            self.assertEqual(mtp[mtp.index("--log-verbosity") + 1], "4")

            df = server_manager.IsolatedLlamaServer(
                watchdog=object(), spec_type="draft-dflash2,ngram-mod", spec_draft_n_max=3, prio=2,
                slot_save_path=Path("/tmp/slots_test"),
            ).build_cmd()
            self.assertEqual(df[df.index("--spec-type") + 1], "draft-dflash2,ngram-mod")
            self.assertEqual(df[df.index("--spec-draft-model") + 1], "/models/dflash2.gguf")
            self.assertEqual(df[df.index("--spec-draft-ngl") + 1], "99")
            self.assertEqual(df[df.index("--spec-draft-prio") + 1], "2")
            self.assertEqual(df[df.index("--spec-draft-n-max") + 1], "3")
            self.assertNotIn("--spec-draft-p-min", df)
            self.assertEqual(df[df.index("--slot-save-path") + 1], "/tmp/slots_test")


class OrphanReclaimTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = Path(self.tmp.name) / "state"
        self.events = []

    def tearDown(self):
        self.tmp.cleanup()

    def log(self, event, details):
        self.events.append((event, details))

    def test_no_record_or_corrupt_record_touches_nothing(self):
        killed = []
        servers = [{"pid": 4242, "command": "/x/llama-server --port 9000 --model Qwen4-35B-A3B"}]
        find = lambda **kw: servers  # noqa: E731
        self.assertEqual(server_manager.reclaim_orphaned_server(
            self.state, self.log, find_servers_fn=find, kill_fn=lambda *a: killed.append(a)), [])
        self.state.mkdir(parents=True)
        (self.state / "server.json").write_text("{corrupt")
        self.assertEqual(server_manager.reclaim_orphaned_server(
            self.state, self.log, find_servers_fn=find, kill_fn=lambda *a: killed.append(a)), [])
        self.assertFalse((self.state / "server.json").exists())
        self.assertEqual(killed, [])

    def test_only_the_recorded_pid_and_port_are_stopped(self):
        server_manager._write_json_atomic(self.state / "server.json", {"pid": 4242, "port": 9000})
        running = {
            4242: "/x/llama-server --port 9000 --model Qwen4-35B-A3B",
            5151: "/x/llama-server --port 9001 --model Qwen4-35B-A3B",  # not ours
        }
        find = lambda **kw: [{"pid": pid, "command": cmd} for pid, cmd in running.items()]  # noqa: E731
        killed = []

        def kill(pid, sig):
            killed.append((pid, sig))
            running.pop(pid, None)

        self.assertEqual(server_manager.reclaim_orphaned_server(
            self.state, self.log, find_servers_fn=find, kill_fn=kill), [4242])
        self.assertEqual(killed, [(4242, signal.SIGTERM)])
        self.assertIn(5151, running)
        self.assertFalse((self.state / "server.json").exists())
        self.assertEqual(self.events[-1][0], "orphan_reclaimed")

    def test_recycled_pid_with_other_port_is_not_killed(self):
        server_manager._write_json_atomic(self.state / "server.json", {"pid": 4242, "port": 9000})
        find = lambda **kw: [{"pid": 4242, "command": "/x/llama-server --port 9999 --model Qwen4-35B-A3B"}]  # noqa
        killed = []
        server_manager.reclaim_orphaned_server(self.state, self.log, find_servers_fn=find,
                                               kill_fn=lambda *a: killed.append(a))
        self.assertEqual(killed, [])

    def test_unkillable_orphan_stops_safely(self):
        server_manager._write_json_atomic(self.state / "server.json", {"pid": 4242, "port": 9000})
        find = lambda **kw: [{"pid": 4242, "command": "/x/llama-server --port 9000 --model Qwen4-35B-A3B"}]  # noqa
        with self.assertRaisesRegex(RuntimeError, "MANUAL_INTERVENTION_SAFE_STOP"):
            server_manager.reclaim_orphaned_server(self.state, self.log, find_servers_fn=find,
                                                   kill_fn=lambda *a: None, wait_s=0.1)
        self.assertEqual(self.events[-1][0], "manual_intervention_required")

    def test_real_orphan_is_reclaimed(self):
        proc = _fake_server(self.tmp.name, 47123)
        try:
            server_manager._write_json_atomic(self.state / "server.json", {"pid": proc.pid, "port": 47123})
            find = lambda **kw: [  # noqa: E731
                p for p in server_manager.find_qwen4_servers(include_raw_command=True) if p["pid"] == proc.pid]
            self.assertEqual(len(find()), 1)
            self.assertEqual(server_manager.reclaim_orphaned_server(self.state, self.log, find_servers_fn=find),
                             [proc.pid])
            proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                proc.kill()


class GuardTests(unittest.TestCase):
    def test_guard_stops_server_when_owner_is_sigkilled(self):
        with tempfile.TemporaryDirectory() as tmp:
            owner_code = (
                "import subprocess, sys, time\n"
                f"sys.path.insert(0, {str(ROOT)!r})\n"
                "from src.backend import server_manager as sm\n"
                f"exe = {str(Path(tmp) / 'llama-server')!r}\n"
                "fake = subprocess.Popen([exe, '--port', '47124', '--model', 'Qwen4-35B-A3B-fake'],"
                " start_new_session=True)\n"
                "subprocess.Popen([sys.executable, '-I', '-c', sm._GUARD_CODE, str(fake.pid), '47124'],"
                " stdin=subprocess.PIPE, start_new_session=True, close_fds=True)\n"
                "print(fake.pid, flush=True)\n"
                "time.sleep(120)\n"
            )
            exe = Path(tmp) / "llama-server"
            exe.write_text("#!/usr/bin/python3\nimport time\ntime.sleep(120)\n", encoding="utf-8")
            exe.chmod(0o755)
            owner = subprocess.Popen([sys.executable, "-c", owner_code], stdout=subprocess.PIPE, text=True)
            server_pid = int(owner.stdout.readline())
            try:
                time.sleep(0.5)
                self.assertTrue(_alive(server_pid))
                owner.kill()  # SIGKILL: no finally blocks, no context-manager cleanup
                owner.wait(timeout=5)
                end = time.monotonic() + 20
                while time.monotonic() < end and _alive(server_pid):
                    time.sleep(0.2)
                self.assertFalse(_alive(server_pid), "guard must stop the orphaned server")
            finally:
                if _alive(server_pid):
                    os.kill(server_pid, signal.SIGKILL)
                owner.stdout.close()

    def test_guard_leaves_unrelated_process_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = _fake_server(tmp, 47125)
            try:
                guard = subprocess.Popen([sys.executable, "-I", "-c", server_manager._GUARD_CODE,
                                          str(proc.pid), "47999"], stdin=subprocess.PIPE)
                guard.stdin.close()
                guard.wait(timeout=10)
                self.assertTrue(_alive(proc.pid))
            finally:
                proc.kill()
                proc.wait(timeout=5)


class PendingRestoreTests(unittest.TestCase):
    def test_crashed_owner_debt_is_restored_by_next_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            lp, txp = Path(tmp) / "gpu.lock", Path(tmp) / "tx.jsonl"
            state = {"loaded": True}

            def runner(cmd, **kw):
                if cmd[1] == "ps":
                    arr = ([{"identifier": "qwen4-optimized", "modelKey": "qwen4-35b-a3b", "status": "idle",
                             "queued": 0}] if state["loaded"] else [])
                    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(arr), stderr="")
                if cmd[1] in ("unload", "load"):
                    state["loaded"] = cmd[1] == "load"
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                raise AssertionError(cmd)

            find = lambda **kw: [{"pid": 99999}] if state["loaded"] else []  # noqa: E731
            crashed = server_manager.LMStudioCoordinator(lock_path=lp, tx_log_path=txp, runner=runner,
                                                         find_servers_fn=find)
            crashed.__enter__()
            pending = server_manager.runtime_state_dir(lp) / "lms_pending_restore.json"
            self.assertFalse(state["loaded"])
            self.assertEqual(json.loads(pending.read_text())[0]["identifier"], "qwen4-optimized")
            crashed.gpu_lock.release()  # what the OS does when the owner dies: no __exit__, no restore

            with server_manager.LMStudioCoordinator(lock_path=lp, tx_log_path=txp, runner=runner,
                                                    find_servers_fn=find):
                self.assertFalse(state["loaded"])
            self.assertTrue(state["loaded"], "the next session must reload what the crashed one unloaded")
            self.assertFalse(pending.exists())
            events = [json.loads(line)["event"] for line in txp.read_text().splitlines()]
            self.assertIn("pending_restore_adopted", events)

            # recover() alone, after another crash: restores without starting anything.
            again = server_manager.LMStudioCoordinator(lock_path=lp, tx_log_path=txp, runner=runner,
                                                       find_servers_fn=find)
            again.__enter__()
            again.gpu_lock.release()
            self.assertFalse(state["loaded"])
            server_manager.LMStudioCoordinator(lock_path=lp, tx_log_path=txp, runner=runner,
                                               find_servers_fn=find).recover()
            self.assertTrue(state["loaded"])
            self.assertFalse(pending.exists())

    def test_already_reloaded_model_is_not_loaded_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            lp, txp = Path(tmp) / "gpu.lock", Path(tmp) / "tx.jsonl"
            server_manager._write_json_atomic(server_manager.runtime_state_dir(lp) / "lms_pending_restore.json",
                                              [{"identifier": "qwen4-optimized", "modelKey": "qwen4-35b-a3b"}])
            calls = []

            def runner(cmd, **kw):
                calls.append(cmd[1])
                arr = [{"identifier": "qwen4-optimized", "modelKey": "qwen4-35b-a3b", "status": "idle", "queued": 0}]
                return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(arr), stderr="")

            server_manager.LMStudioCoordinator(lock_path=lp, tx_log_path=txp, runner=runner,
                                               find_servers_fn=lambda **kw: []).recover()
            self.assertNotIn("load", calls)
            self.assertFalse((server_manager.runtime_state_dir(lp) / "lms_pending_restore.json").exists())



class ClientTemplateTests(unittest.TestCase):
    """Real-model finding (Phase 0, 2026-12-08): the Qwen4 template rejects reasoning_effort=off unless
    enable_thinking=false is sent too; the chat endpoint otherwise enables thinking by default."""

    def test_off_effort_reaches_the_model_and_other_levels_are_unchanged(self):
        from src.core import deepconf
        from tests.fake_llama_server import FakeLlamaServer
        with FakeLlamaServer(api_key="k") as fake:
            client = deepconf.DeepConfClient(fake.base_url, fake.headers)
            for effort in ("off", "low", "high", "xhigh"):
                tr = client.generate_trajectory([{"role": "user", "content": "hi"}], reasoning_effort=effort,
                                                max_tokens=64, reasoning_cap=None, timeout=30)
                self.assertIsNone(tr.infra_error, effort)
                self.assertEqual(tr.content, "OK")
            sent = [r["body"]["chat_template_kwargs"] for r in fake.requests]
        self.assertEqual(sent, [{"reasoning_effort": "off", "enable_thinking": False},
                                {"reasoning_effort": "low"}, {"reasoning_effort": "high"},
                                {"reasoning_effort": "xhigh"}])

    def test_server_error_text_is_reported(self):
        from src.core import deepconf
        from tests.fake_llama_server import FakeLlamaServer
        with FakeLlamaServer() as fake:
            client = deepconf.DeepConfClient(fake.base_url, {})
            with patch.object(deepconf, "template_kwargs", lambda effort: {"reasoning_effort": effort}):
                tr = client.generate_trajectory([{"role": "user", "content": "hi"}], reasoning_effort="off",
                                                max_tokens=64, timeout=30)
        self.assertIn("HTTP 500", tr.infra_error)
        self.assertIn("Conflicting thinking settings", tr.infra_error)

if __name__ == "__main__":
    unittest.main()
