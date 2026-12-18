"""Offline tests for V7 TODO 4-10 (Max isolated project replicas & root merge verification),
V7 TODO 4-9 (selective exact /tokenize precheck for CJK/dense-JSON/near-limit prompts),
and workbench statusbar accelerator/warmup badge + frontend safety redline."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient, TrajectoryResult  # noqa: E402
from src.harness import max_mode  # noqa: E402
from src.harness.agent_loop import AgentConfig, run_agent  # noqa: E402
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.scheduler import (  # noqa: E402
    ScheduledClient,
    SlotScheduler,
    estimate_prompt_tokens,
    prompt_token_risk,
    resolve_prompt_tokens,
)
from src.harness.sessions import SessionStore  # noqa: E402
from src.harness.workspace import Workspace  # noqa: E402
from src.server.runtime import ModelRuntime, RuntimeLLM, RuntimeSettings, url_launcher  # noqa: E402
from src.verifiers.svg_runtime import find_node_executable  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402


def _call(name: str, **args):
    return (name, json.dumps(args, ensure_ascii=False))


class MaxReplicaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SessionStore(Path(self.tmp.name))

    def test_existing_project_replicas_isolate_imports_and_promote_to_root(self):
        """4-10: each Max branch runs tests against ITS OWN modified replica files, never stale root or siblings,
        and the Lead promotes the winning fix to root and re-verifies with real unittest."""
        def respond(body):
            msgs = body["messages"]
            sys_txt = msgs[0]["content"]
            first_user = msgs[1]["content"]
            if "independent solvers working in parallel" in sys_txt:
                if "_max/r1/attempt_1/" in first_user:
                    if len(msgs) == 2:
                        return {"tool_calls": [_call(
                            "edit_file",
                            path="_max/r1/attempt_1/calc.py",
                            old="return a - b",
                            new="return a + b",
                        )]}
                    if len(msgs) == 4:
                        return {"tool_calls": [_call("run_tests", path="_max/r1/attempt_1/test_calc.py")]}
                    return {"content": "Fixed add() in _max/r1/attempt_1/calc.py; tests pass."}
                if "_max/r1/attempt_2/" in first_user:
                    # Does NOT fix calc.py; runs tests using bare path 'test_calc.py' (maps into attempt_2 replica!).
                    if len(msgs) == 2:
                        return {"tool_calls": [_call("run_tests", path="test_calc.py")]}
                    return {"content": "Confirmed test fails before fix."}
                if "_max/r1/attempt_3/" in first_user:
                    # Tries to write root calc.py (must be refused), then writes a note in own replica.
                    if len(msgs) == 2:
                        return {"tool_calls": [
                            _call("write_file", path="calc.py", content="def add(a, b): return 0\n"),
                            _call("write_file", path="_max/r1/attempt_3/notes.txt", content="edge check\n"),
                        ]}
                    return {"content": "Checked edge cases."}
            # Lead Judge: verifies dossier lists ONLY modified/added files (not untouched pkg/helper.py),
            # promotes attempt_1's calc.py via assemble_files, and re-runs root test_calc.py!
            if len(msgs) == 2:
                self.assertIn("modified calc.py <- _max/r1/attempt_1/calc.py", first_user)
                self.assertNotIn("pkg/helper.py <-", first_user)
                self.assertIn("run_tests _max/r1/attempt_1/test_calc.py: ok", first_user)
                self.assertIn("run_tests test_calc.py: FAILED", first_user)
                return {"tool_calls": [_call(
                    "assemble_files", path="calc.py", parts=["_max/r1/attempt_1/calc.py"]
                )]}
            if len(msgs) == 4:
                return {"tool_calls": [_call("run_tests", path="test_calc.py")]}
            return {"content": "Promoted winning fix to calc.py and re-verified root tests."}

        with FakeLlamaServer(respond=respond, n_slots=5) as fake:
            core = HarnessCore(
                DeepConfClient(fake.base_url, {}), self.store,
                scheduler=SlotScheduler(5, 196608),
                solo_config=AgentConfig(compact_at_tokens=115000),
            )
            try:
                sid = core.create_session("existing-repo-max", "solo")["id"]
                ws = core._session(sid).workspace
                ws.write_text("calc.py", "from pkg.helper import scale\ndef add(a, b):\n    return a - b\n")
                ws.write_text("pkg/__init__.py", "")
                ws.write_text("pkg/helper.py", "def scale(x):\n    return x\n")
                ws.write_text(
                    "test_calc.py",
                    "import unittest\nfrom calc import add\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_add(self):\n"
                    "        self.assertEqual(add(2, 3), 5)\n",
                )

                core.send_message(sid, "Fix the bug in calc.py so test_calc.py passes", effort="max")
                outcome = core.wait(sid, timeout=30.0)
                self.assertEqual(outcome["status"], "done")
                self.assertIn("return a + b", ws.read_text("calc.py"))
                # Attempt 2's replica must still have the original buggy code (strict branch isolation).
                self.assertIn("return a - b", ws.read_text("_max/r1/attempt_2/calc.py"))
                # Verify real host test passed at root on the Lead's final verification!
                lead_tests = [
                    e for e in core.events(sid)
                    if e["type"] == "tool_finished" and e["agent"] == "solo" and e["tool"] == "run_tests"
                ]
                self.assertTrue(lead_tests and lead_tests[-1]["ok"], lead_tests)
                # Verify member_report for attempt_1 lists ONLY modified calc.py (not untouched seeded files).
                reports = {e["report"]["name"]: e["report"] for e in core.events(sid) if e["type"] == "member_report"}
                self.assertEqual([f["target"] for f in reports["attempt_1"]["files"]], ["calc.py"])
                self.assertEqual(reports["attempt_2"]["files"], [])
            finally:
                core.shutdown(5.0)

    def test_replica_budget_guardrail_falls_back_cleanly_on_oversized_project(self):
        ws = Workspace(Path(self.tmp.name) / "huge_ws")
        for i in range(5):
            ws.write_text(f"f{i}.py", f"x = {i}\n")
        specs = [
            max_mode.AttemptSpec("attempt_1", "sub_attempt_1", "A", "g", 42, owns=["_max/r1/attempt_1/"]),
            max_mode.AttemptSpec("attempt_2", "sub_attempt_2", "B", "g", 143, owns=["_max/r1/attempt_2/"]),
        ]
        with mock.patch.object(max_mode, "MAX_REPLICA_FILES", 2):
            seeded, hashes = max_mode._seed_project_replicas(ws, specs)
        self.assertEqual(seeded, [])
        self.assertEqual(hashes, {})
        self.assertFalse(any(r.startswith("_max/") for r, _ in ws.files()))


class TokenPrecheckTests(unittest.TestCase):
    def test_prompt_token_risk_triggers_selectively_for_cjk_dense_json_and_near_limit(self):
        # Short prompt (< 42% of limit): never triggers.
        _, probe, reason = prompt_token_risk([{"role": "user", "content": "hello world"}], budget=10000)
        self.assertFalse(probe)
        self.assertEqual(reason, "below_floor")

        # Mid-size English prose (~55% of limit): low risk, skip /tokenize.
        en = "The quick brown fox jumps over the lazy dog. " * 370  # ~16,650 chars -> ~5,614 heuristic vs 10,000
        _, probe, reason = prompt_token_risk([{"role": "user", "content": en}], budget=10000)
        self.assertFalse(probe)
        self.assertEqual(reason, "low_risk")

        # Dense CJK (~58% of limit): triggers dense_cjk precheck!
        zh = "甲方应于合同签署后三十日内完成全部条款修订与核验。" * 720  # ~17,280 chars -> ~5,824 heuristic
        _, probe, reason = prompt_token_risk([{"role": "user", "content": zh}], budget=10000)
        self.assertTrue(probe)
        self.assertEqual(reason, "dense_cjk")

        # Dense numeric JSON (~46% of limit): triggers dense_json precheck!
        js = json.dumps([{"id": i, "v": i * 17, "ok": [1, 2, 3]} for i in range(420)])
        est = estimate_prompt_tokens([{"role": "user", "content": js}])
        _, probe, reason = prompt_token_risk([{"role": "user", "content": js}], budget=int(est / 0.46))
        self.assertTrue(probe)
        self.assertEqual(reason, "dense_json")

        # Plain English ASCII near limit is already overestimated by chars//3 -> skip unnecessary /tokenize!
        en_big = "word " * 5000  # ~25,000 chars -> ~8,397 heuristic
        _, probe, reason = prompt_token_risk([{"role": "user", "content": en_big}], budget=10000)
        self.assertFalse(probe)
        self.assertEqual(reason, "low_risk")

    def test_deepconf_count_prompt_tokens_and_offline_runtime_never_loads_model(self):
        with FakeLlamaServer(n_slots=2) as fake:
            client = DeepConfClient(fake.base_url, {})
            n = client.count_prompt_tokens([{"role": "user", "content": "x" * 400}], reasoning_effort="off")
            self.assertIsInstance(n, int)
            self.assertGreater(n, 50)
            # Confirm FakeLlamaServer saw both /apply-template and /tokenize.
            paths = [r["path"] for r in fake.requests]
            self.assertIn("/apply-template", paths)
            self.assertIn("/tokenize", paths)

        # Unreachable server fails safe to None without raising.
        bad_client = DeepConfClient("http://127.0.0.1:1", {})
        self.assertIsNone(bad_client.count_prompt_tokens([{"role": "user", "content": "hi"}], timeout_s=0.3))

        # RuntimeLLM.count_prompt_tokens returns None immediately when offline (must NOT auto-load!).
        started = []
        rt = ModelRuntime(RuntimeSettings(warmup_slots=False), url_launcher("http://127.0.0.1:1", kind="test"))
        rt.start = lambda: started.append(True)  # type: ignore[assignment]
        rllm = RuntimeLLM(rt)
        self.assertIsNone(rllm.count_prompt_tokens([{"role": "user", "content": "hi"}]))
        self.assertEqual(started, [])

    def test_exact_tokenize_triggers_compaction_and_scheduler_budget_clamp_for_dense_cjk(self):
        # Heuristic estimates ~600 tokens (< compact_at=900 and < budget=950),
        # while exact /tokenize reports 1,050 tokens -> must trigger pre-turn compaction!
        zh_turn1 = "这是一份密集的中文合同修订条款记录，包含多条关键金额与日期约束。" * 35
        zh_turn2 = "请核对第二轮补充协议里的最新交付日期与违约金条款。" * 25

        class ExactCJKClient:
            def __init__(self):
                self.tokenize_calls = 0
                self.seen_messages = []
                self.seen_max_tokens = []

            def count_prompt_tokens(self, messages, tools=None, **kwargs):
                self.tokenize_calls += 1
                total_chars = sum(len(str(m.get("content") or "")) for m in messages)
                # Simulate real Qwen4 CJK density: ~0.65 tokens per Chinese char (~2x heuristic!)
                return int(total_chars * 0.65)

            def generate_trajectory(self, messages, **kwargs):
                self.seen_messages.append(list(messages))
                self.seen_max_tokens.append(kwargs.get("max_tokens"))
                return TrajectoryResult(
                    branch_id="b", content="已核对完成", reasoning="", wall_s=0.01, ttft_s=0.01,
                    prompt_tokens=300, reasoning_tokens=0, content_tokens=8, total_gen_tokens=8,
                    finish_reason="stop", mean_conf=0.0, min_group_conf_64=0.0, tail_conf_10pct=0.0,
                    mean_chosen_lp=0.0, pruned_early=False, prune_reason=None, aborted=False,
                    abort_reason=None, infra_error=None, budget_charge_tokens=8,
                )

        # 1) Pre-turn compaction in agent_loop rescues a 15K-char dense Chinese contract even when heuristic < compact_at!
        zh_contract = "这是一份密集的中文合同修订条款记录，包含多条关键金额与日期约束。" * 500  # ~15,500 chars -> heur ~5,230, exact ~10,075!
        zh_followup = "请核对第二轮补充协议里的最新交付日期与违约金条款。" * 60
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(Path(tmp) / "task")
            c = ExactCJKClient()
            history = [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": zh_contract},
                {"role": "assistant", "content": "第一轮合同条款已整理完毕。"},
            ]
            # Confirm heuristic alone would have MISSED compact_at=8000, while exact /tokenize catches it!
            combined = [*history, {"role": "user", "content": zh_followup}]
            heur = estimate_prompt_tokens(combined)
            self.assertLess(heur, 8000)
            self.assertGreater(c.count_prompt_tokens(combined), 8000)
            c.tokenize_calls = 0

            cfg = AgentConfig(tools=["read_file"], system="sys", effort="high", compact_at_tokens=8000)
            res = run_agent(c, zh_followup, cfg, workspace=ws, history=history)
            self.assertEqual(res.status, "done")
            self.assertGreaterEqual(c.tokenize_calls, 1)
            # Confirm compaction actually archived the long turn-1 Chinese contract and replaced it with a host note!
            self.assertTrue(any("[HOST NOTE]" in str(m.get("content") or "") for m in c.seen_messages[0]))
            self.assertTrue(any(rel.startswith("_inputs/turn_") for rel, _ in ws.files()))

        # 2) ScheduledClient uses exact /tokenize when dense CJK is >= 52% of budget and clamps max_tokens!
        c2 = ExactCJKClient()
        sched = SlotScheduler(2, 1000)  # budget = 900
        sclient = ScheduledClient(sched, c2, "s1:main", kind="main")
        zh_mid = zh_turn1 + "补充条款细节确认。" * 24  # ~1,301 chars -> heuristic ~497 (>=52% of 900), exact ~845!
        tr = sclient.generate_trajectory([{"role": "user", "content": zh_mid}], max_tokens=500, reasoning_effort="high")
        self.assertFalse(tr.aborted)
        self.assertGreaterEqual(c2.tokenize_calls, 1)
        # Heuristic room would have been ~403, exact room is 900 - 845 = 55!
        self.assertLess(c2.seen_max_tokens[0], 100)

        # Exceeding budget after exact tokenize raises ValueError cleanly before calling model.
        msgs_over = [{"role": "user", "content": zh_turn1 + zh_turn2}]  # heuristic ~660, exact ~1100 > 900!
        with self.assertRaisesRegex(ValueError, "exceeds the scheduler context budget"):
            sclient.generate_trajectory(msgs_over, max_tokens=500, reasoning_effort="high")


class FrontendAccelBadgeTests(unittest.TestCase):
    def test_frontend_syntax_security_redline_and_accel_badge_formatting(self):
        app_js = (ROOT / "web/app.js").read_text(encoding="utf-8")
        md_js = (ROOT / "web/md.js").read_text(encoding="utf-8")
        forbidden = (
            "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write",
            "eval(", "new Function", ".href =", 'setAttribute("href"', "setAttribute('href'",
        )
        for name, src in (("web/app.js", app_js), ("web/md.js", md_js)):
            for pat in forbidden:
                self.assertNotIn(pat, src, f"Forbidden DOM/eval pattern {pat!r} found in {name}")

        node = find_node_executable()
        self.assertIsNotNone(node, "node executable is required for JS syntax check")
        for script in (ROOT / "web/app.js", ROOT / "web/md.js"):
            r = subprocess.run([str(node), "--check", str(script)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

        # Extract formatAccelLabel and verify its exact outputs across all accelerator configurations.
        m = re.search(r"function formatAccelLabel\([\s\S]*?\n\}", app_js)
        self.assertIsNotNone(m)
        probe_js = m.group(0) + """
console.log(JSON.stringify({
  plain: formatAccelLabel("none", null),
  ngram: formatAccelLabel("ngram-mod", null),
  mtp: formatAccelLabel("draft-mtp", 2),
  df2: formatAccelLabel("draft-dflash2", 3),
  combo: formatAccelLabel("draft-dflash2,ngram-mod", 3),
}));
"""
        r = subprocess.run([str(node), "-e", probe_js], capture_output=True, text=True, check=True)
        got = json.loads(r.stdout)
        self.assertEqual(got, {
            "plain": "plain",
            "ngram": "ngram",
            "mtp": "MTP n=2",
            "df2": "DFlash2 n=3",
            "combo": "DFlash2+ngram n=3",
        })
        index_html = (ROOT / "web/index.html").read_text(encoding="utf-8")
        self.assertIn('id="model-profile"', index_html)
        self.assertIn('class="accel-tag profile-btn hidden"', index_html)
        self.assertIn('<span id="effort-label">High</span>', index_html)
        self.assertIn('const DEFAULT_EFFORT = { quick: "high", solo: "high", ultra: "high" };', app_js)


if __name__ == "__main__":
    unittest.main()
