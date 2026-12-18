"""Plan A zero-risk speed improvements: slot warmup, conservative Max tail-grace trimming,
and Speed Arena v2 offline dry-run & log parser verification."""
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import speed_arena_v2  # noqa: E402
from src.core.deepconf import DeepConfClient, TrajectoryResult  # noqa: E402
from src.harness import max_mode  # noqa: E402
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.scheduler import SlotScheduler  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.server.runtime import ModelRuntime, RuntimeSettings, default_slot_warmup, url_launcher  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402


def _tr(content: str, *, aborted: bool = False, abort_reason: str = None, tool_calls=None) -> TrajectoryResult:
    return TrajectoryResult(
        branch_id="b", content=content, reasoning="", wall_s=0.05, ttft_s=0.01,
        prompt_tokens=64, reasoning_tokens=0, content_tokens=max(1, len(content) // 4),
        total_gen_tokens=max(1, len(content) // 4), finish_reason="cancelled" if aborted else "stop",
        mean_conf=0.0, min_group_conf_64=0.0, tail_conf_10pct=0.0, mean_chosen_lp=0.0,
        pruned_early=aborted, prune_reason=abort_reason, aborted=aborted, abort_reason=abort_reason,
        infra_error=None, budget_charge_tokens=max(1, len(content) // 4),
        tool_calls=list(tool_calls or []),
    )


class WarmupTests(unittest.TestCase):
    def test_idle_runtime_runs_default_slot_warmup_and_populates_slot0_prefix(self):
        def respond(body):
            return {"content": "ok"}

        with FakeLlamaServer(respond=respond, n_slots=5) as fake:
            rt = ModelRuntime(
                RuntimeSettings(warmup_slots=True, idle_unload_minutes=0),
                url_launcher(fake.base_url, kind="test"),
                warmup_fn=default_slot_warmup,
            )
            try:
                rt.start()
                client = rt.wait_client(timeout=5.0)
                self.assertIsNotNone(client)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not rt.warmup_done:
                    time.sleep(0.02)
                self.assertTrue(rt.warmup_done)
                paths = [r["path"] for r in fake.requests]
                self.assertEqual(paths, ["/apply-template", "/completion"])
                tpl_body = fake.requests[0]["body"]
                comp_body = fake.requests[1]["body"]
                self.assertFalse(tpl_body["add_generation_prompt"])
                self.assertEqual(tpl_body["chat_template_kwargs"]["reasoning_effort"], "high")
                self.assertEqual(len(tpl_body["messages"]), 1)
                self.assertEqual(tpl_body["messages"][0]["role"], "system")
                tool_names = [t["function"]["name"] for t in tpl_body["tools"]]
                self.assertIn("spawn_subagents", tool_names)
                self.assertIn("edit_file", tool_names)
                self.assertIn("web_search", tool_names)
                self.assertEqual(comp_body["id_slot"], 0)
                self.assertEqual(comp_body["n_predict"], 0)
                self.assertTrue(comp_body["cache_prompt"])
                self.assertNotIn("<|im_start|>user", comp_body["prompt"])
                self.assertNotIn("<|im_start|>assistant", comp_body["prompt"])

                # A real turn-1 chat message on slot 0 with the same system+tools+effort hits the full warmed prefix.
                tr = client.generate_trajectory(
                    [*tpl_body["messages"], {"role": "user", "content": "Build a tiny calculator"}],
                    reasoning_effort="high",
                    tools=tpl_body["tools"],
                    id_slot=0,
                    max_tokens=32,
                    logprobs=False,
                )
                self.assertGreater(tr.cached_tokens, 200)
                self.assertEqual(tr.cached_tokens, len(comp_body["prompt"]) // 4)
            finally:
                rt.release()

    def test_turbo_profile_warms_solo_prompt_and_defaults_prio_none(self):
        self.assertIsNone(RuntimeSettings().prio)

        def respond(body):
            return {"content": "ok"}

        with FakeLlamaServer(respond=respond, n_slots=2) as fake:
            rt = ModelRuntime(
                RuntimeSettings(profile="turbo", parallel=2, ctx_size=131072, warmup_slots=True, idle_unload_minutes=0),
                url_launcher(fake.base_url, kind="test"),
                warmup_fn=default_slot_warmup,
            )
            try:
                rt.start()
                client = rt.wait_client(timeout=5.0)
                self.assertIsNotNone(client)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not rt.warmup_done:
                    time.sleep(0.02)
                self.assertTrue(rt.warmup_done)
                tpl_body = fake.requests[0]["body"]
                tool_names = [t["function"]["name"] for t in tpl_body["tools"]]
                self.assertNotIn("spawn_subagents", tool_names)
                self.assertNotIn("send_back", tool_names)
                self.assertIn("write_file", tool_names)
                self.assertIn("edit_file", tool_names)
                self.assertIn("working alone", tpl_body["messages"][0]["content"])
            finally:
                rt.release()

    def test_busy_runtime_skips_warmup_and_begin_call_cancels_in_flight_warmup(self):
        called = []
        rt_busy = ModelRuntime(
            RuntimeSettings(warmup_slots=True, idle_unload_minutes=0),
            url_launcher("http://127.0.0.1:1", kind="test"),
            is_busy=lambda: True,
            warmup_fn=lambda client, cancel: called.append(True),
        )
        try:
            rt_busy.start()
            self.assertIsNotNone(rt_busy.wait_client(timeout=5.0))
            time.sleep(0.08)
            self.assertEqual(called, [])
            self.assertFalse(rt_busy.warmup_done)
        finally:
            rt_busy.release()

        started = threading.Event()
        cancelled_flag = threading.Event()

        def slow_warmup(_client, cancel):
            started.set()
            if cancel.wait(2.0):
                cancelled_flag.set()

        rt = ModelRuntime(
            RuntimeSettings(warmup_slots=True, idle_unload_minutes=0),
            url_launcher("http://127.0.0.1:1", kind="test"),
            warmup_fn=slow_warmup,
        )
        try:
            rt.start()
            self.assertIsNotNone(rt.wait_client(timeout=5.0))
            self.assertTrue(started.wait(2.0))
            rt._begin_call()
            rt._end_call()
            self.assertTrue(cancelled_flag.wait(2.0))
            self.assertFalse(rt.warmup_done)
        finally:
            rt.release()


class MaxTailGraceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_chat_max_trims_hanging_third_branch_and_synthesizes_cleanly(self):
        class HangingLLM:
            def generate_trajectory(self, messages, **kwargs):
                bid = kwargs.get("branch_id", "")
                cancel = kwargs.get("cancel_event")
                if bid == "quick_max_synth":
                    return _tr("Final synthesized answer: 42")
                if "attempt_3" in bid:
                    deadline = time.monotonic() + 3.0
                    while time.monotonic() < deadline:
                        if cancel is not None and cancel.is_set():
                            return _tr("", aborted=True, abort_reason="sibling_early_exit")
                        time.sleep(0.01)
                    return _tr("Too late")
                return _tr("42")

        core = HarnessCore(HangingLLM(), self.store, scheduler=SlotScheduler(5, 65536))
        try:
            sid = core.create_session("Quick Max Tail", mode="quick")["id"]
            with mock.patch.object(max_mode, "TAIL_GRACE_S", 0.08):
                core.send_message(sid, "What is 6*7?", effort="max")
                outcome = core.wait(sid, timeout=5.0)
            self.assertEqual(outcome["status"], "done")
            reports = {e["report"]["name"]: e["report"] for e in core.events(sid) if e["type"] == "member_report"}
            self.assertEqual(reports["attempt_1"]["status"], "done")
            self.assertEqual(reports["attempt_2"]["status"], "done")
            self.assertEqual(reports["attempt_3"]["status"], "tail_trimmed")
            answers = [e for e in core.events(sid) if e["type"] == "answer"]
            self.assertIn("42", answers[-1]["text"])
        finally:
            core.shutdown(5.0)

    def test_work_max_only_trims_after_two_verified_passes(self):
        # Attempt 1 runs python (PASS), Attempt 2 answers WITHOUT running any verification tool,
        # so tail grace must NOT fire early — Attempt 3 must be allowed to finish cleanly.
        attempt3_finished = threading.Event()
        calls_seen = {}

        class SelectiveLLM:
            def generate_trajectory(self, messages, **kwargs):
                bid = kwargs.get("branch_id", "")
                cancel = kwargs.get("cancel_event")
                n = calls_seen.get(bid, 0) + 1
                calls_seen[bid] = n
                if "attempt_1" in bid:
                    if n == 1:
                        return _tr("", tool_calls=[{
                            "id": "c1", "type": "function",
                            "function": {"name": "run_python", "arguments": json.dumps({"code": "print(42)"})},
                        }])
                    return _tr("Verified 42")
                if "attempt_2" in bid:
                    return _tr("Unverified guess 42")  # no tool evidence -> does NOT count as verified
                if "attempt_3" in bid:
                    time.sleep(0.18)  # longer than patched TAIL_GRACE_S=0.05!
                    if cancel is not None and cancel.is_set():
                        return _tr("", aborted=True, abort_reason="sibling_early_exit")
                    attempt3_finished.set()
                    return _tr("Attempt 3 completed 42")
                return _tr("Lead final answer: 42")

        core = HarnessCore(SelectiveLLM(), self.store, scheduler=SlotScheduler(5, 65536))
        try:
            sid = core.create_session("Work Max Tail Guard", mode="solo")["id"]
            with mock.patch.object(max_mode, "TAIL_GRACE_S", 0.05):
                core.send_message(sid, "Compute 6*7", effort="max")
                outcome = core.wait(sid, timeout=10.0)
            self.assertEqual(outcome["status"], "done")
            self.assertTrue(attempt3_finished.is_set(), "attempt_3 should NOT be trimmed when only 1 attempt had passing checks")
            reports = {e["report"]["name"]: e["report"] for e in core.events(sid) if e["type"] == "member_report"}
            self.assertEqual(reports["attempt_3"]["status"], "done")
        finally:
            core.shutdown(5.0)


class SpeedArenaV2OfflineTests(unittest.TestCase):
    def test_parse_server_log_diagnostics_extracts_has_tensor_and_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "srv.log"
            log.write_text(
                "ggml_metal_device_init: has tensor            = true\n"
                "spec: auto-detected speculative type 'draft-dflash2' from the draft model metadata\n"
                "0.00.3 W model has unused tensor blk.40.nextn.eh_proj.weight -- ignoring\n"
                "0.01.0 W real warning here\n",
                encoding="utf-8",
            )
            info = speed_arena_v2.parse_server_log_diagnostics(log)
        self.assertTrue(info["has_tensor"])
        self.assertTrue(any("draft-dflash2" in line for line in info["spec_lines"]))
        self.assertEqual(len(info["warnings"]), 1)
        self.assertIn("real warning", info["warnings"][0])

    def test_speed_arena_v2_dry_run_end_to_end_on_fake_server(self):
        def respond(body):
            msgs = body["messages"]
            last = msgs[-1]["content"]
            if speed_arena_v2.NEEDLE_CODE in last:
                return {"content": f"The code is {speed_arena_v2.NEEDLE_CODE}."}
            return {"content": "Deterministic fake reply."}

        with tempfile.TemporaryDirectory() as tmp, FakeLlamaServer(respond=respond, n_slots=5) as fake:
            rc = speed_arena_v2.main([
                "--dry-run-url", fake.base_url,
                "--arms", "plain,draft_dflash2_n3",
                "--out-dir", tmp,
            ])
            self.assertEqual(rc, 0)
            report = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            summary = (Path(tmp) / "SUMMARY.md").read_text(encoding="utf-8")
        self.assertEqual(len(report["arms"]), 2)
        for rec in report["arms"]:
            wl = rec["workloads"]
            self.assertTrue(wl["code_edit"]["ok"])
            self.assertTrue(wl["parallel_4x"]["ok"])
            self.assertTrue(wl["long_32k_needle"]["needle_hit"])
        self.assertIn("3/3", summary)
        self.assertIn("PASS", summary)

    def test_speed_arena_v2_track_separation_includes_q4km_and_lossless_kv_in_safe_track(self):
        safe = speed_arena_v2.default_arms(include_risky=False)
        safe_names = {a.name for a in safe}
        for want in (
            "plain",
            "draft_dflash2_q4km_n2",
            "draft_dflash2_q4km_n3",
            "draft_dflash2_q4km_n5",
            "draft_dflash2_n3",
            "kv_q8_196k_dflash2_q4km_n3",
            "kv_f16_131k_dflash2_q4km_n3",
            "kv_bf16_131k_dflash2_q4km_n3",
        ):
            self.assertIn(want, safe_names)
        self.assertTrue(all(a.track == "safe" for a in safe))
        self.assertTrue(all(a.cache_idle_slots is False and a.checkpoint_min_step == 4096 for a in safe))
        all_arms = speed_arena_v2.default_arms(include_risky=True)
        risky_names = {a.name for a in all_arms if a.track == "risky"}
        self.assertEqual(risky_names, {"indexer_topk_1024_dflash2_q4km_n3", "indexer_topk_512_dflash2_q4km_n3"})


if __name__ == "__main__":
    unittest.main()
