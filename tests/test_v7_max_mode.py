"""Offline tests for Stage 2 Harness-native Max effort (Chat / Work / Ultra + UI slider)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import overnight_eval as ev  # noqa: E402
from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness.agent_loop import AgentConfig  # noqa: E402
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.orchestrator import UltraSettings  # noqa: E402
from src.harness.scheduler import SlotScheduler  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.verifiers.svg_runtime import find_node_executable  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402


def _call(name: str, **args):
    return (name, json.dumps(args, ensure_ascii=False))


class MaxModeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SessionStore(Path(self.tmp.name))

    def _core(self, fake: FakeLlamaServer, *, slots: int = 5, ctx: int = 196608) -> HarnessCore:
        sched = SlotScheduler(slots, ctx)
        client = DeepConfClient(fake.base_url, {})
        return HarnessCore(client, self.store, scheduler=sched,
                           solo_config=AgentConfig(compact_at_tokens=115000),
                           ultra_settings=UltraSettings(compact_at_tokens=55000, sub_compact_at_tokens=35000))

    def test_chat_max_runs_three_bounded_attempts_synthesizes_and_keeps_clean_history(self):
        def respond(body):
            user = body["messages"][-1]["content"]
            if "SYNTHESIS INSTRUCTIONS" in user:
                return {"content": "Final verified answer: 42"}
            if "Direct rigorous method" in user:
                return {"content": "Direct derivation gives 42", "reasoning_content": "step A"}
            if "Independent alternative method" in user:
                return {"content": "Alternative method gives 42", "reasoning_content": "step B"}
            if "Adversarial & edge-case check" in user:
                return {"content": "Edge-case check confirms 42", "reasoning_content": "step C"}
            return {"content": "Followup normal reply"}

        with FakeLlamaServer(respond=respond, n_slots=5) as fake:
            core = self._core(fake)
            sid = core.create_session("chat-max", "quick")["id"]
            with mock.patch.object(core.llm, "generate_trajectory", wraps=core.llm.generate_trajectory) as gen:
                core.send_message(sid, "Compute answer", effort="max")
                self.assertEqual(core.wait(sid, 30)["status"], "done")

                # Second turn with effort="max" gets unique agent IDs and clean Turn-1 history.
                core.send_message(sid, "Second question", effort="max")
                self.assertEqual(core.wait(sid, 30)["status"], "done")

                # Third turn with normal effort sees only clean user/assistant pairs (no synthesis bloat).
                core.send_message(sid, "Quick check", effort="low")
                self.assertEqual(core.wait(sid, 30)["status"], "done")
            core.shutdown()

            self.assertEqual(len(gen.call_args_list), 9)
            for idx, call_args in enumerate(gen.call_args_list[:8]):
                is_synth = idx in (3, 7)
                self.assertEqual(call_args.kwargs["reasoning_effort"], "xhigh" if is_synth else "high")
                self.assertEqual(call_args.kwargs["reasoning_cap"], 6144 if is_synth else 3072)
                self.assertEqual(call_args.kwargs["answer_budget_on_force"], 2048)
                self.assertTrue(call_args.kwargs["enable_loop_guard"])

            chat_reqs = [r["body"] for r in fake.requests if r["path"].endswith("/chat/completions")]
            # Turn 1: 3 attempts + 1 synth; Turn 2: 3 attempts + 1 synth; Turn 3: 1 normal call = 9
            self.assertEqual(len(chat_reqs), 9)
            for req in chat_reqs[:8]:
                ckw = req.get("chat_template_kwargs") or {}
                self.assertIn(ckw.get("reasoning_effort"), ("high", "xhigh"), "never pass raw 'max' to llama-server")
            # Turn 3 messages must not contain synthesis prompt text from earlier turns.
            turn3_msgs = chat_reqs[-1]["messages"]
            self.assertEqual([m["role"] for m in turn3_msgs], ["system", "user", "assistant", "user", "assistant", "user"])
            self.assertFalse(any("SYNTHESIS INSTRUCTIONS" in m["content"] for m in turn3_msgs))

            events = core.events(sid)
            waves = [e for e in events if e["type"] == "wave_started"]
            self.assertEqual(len(waves), 2)
            self.assertEqual(waves[0]["agent_ids"], {
                "attempt_1": "sub_attempt_1", "attempt_2": "sub_attempt_2", "attempt_3": "sub_attempt_3"})
            self.assertEqual(waves[1]["agent_ids"], {
                "attempt_1": "sub_attempt_1_2", "attempt_2": "sub_attempt_2_2", "attempt_3": "sub_attempt_3_2"})
            finished = [e for e in events if e["type"] == "wave_finished"]
            self.assertIn("3/3 attempts finished", finished[0]["summary"])

    def test_work_max_isolates_scratch_folders_and_hands_verified_dossier_to_lead(self):
        lock = threading.Lock()
        seen_attempts = set()

        def respond(body):
            msgs = body["messages"]
            sys_txt = msgs[0]["content"]
            first_user = msgs[1]["content"]
            if "independent solvers working in parallel" in sys_txt:
                for name in ("attempt_1", "attempt_2", "attempt_3"):
                    folder = f"_max/r1/{name}/"
                    if folder in first_user:
                        # Turn 1: try to escape scope on attempt_3 (must be refused), write own scratch on all
                        if len(msgs) == 2:
                            with lock:
                                seen_attempts.add(name)
                            calls = [_call("write_file", path=f"{folder}check.py", content="print('OK_42')\n")]
                            if name == "attempt_3":
                                calls.append(_call("write_file", path="root_escape.py", content="bad"))
                            return {"tool_calls": calls}
                        if len(msgs) in (4, 5):
                            return {"tool_calls": [_call("run_python", path=f"{folder}check.py")]}
                        return {"content": f"{name} verified OK_42"}
            # Lead solo judge receives dossier, writes final deliverable in root, answers.
            if len(msgs) == 2:
                self.assertIn("MAX MODE — PARALLEL VERIFICATION DOSSIER", first_user)
                self.assertIn("attempt_1", first_user)
                self.assertIn("run_python _max/r1/attempt_1/check.py: ok", first_user)
                return {"tool_calls": [_call("write_file", path="deliverable.py", content="ANSWER = 42\n")]}
            return {"content": "Final deliverable written and verified: 42"}

        with FakeLlamaServer(respond=respond, n_slots=5) as fake:
            core = self._core(fake)
            sid = core.create_session("work-max", "solo")["id"]
            core.send_message(sid, "Build deliverable.py with ANSWER=42", effort="max")
            self.assertEqual(core.wait(sid, 60)["status"], "done")
            ws = self.store.open(sid).workspace
            files = {p for p, _ in ws.files()}
            self.assertIn("deliverable.py", files)
            self.assertNotIn("root_escape.py", files, "attempt write_scope must block root writes")
            self.assertIn("_max/r1/attempt_1/check.py", files)
            # Grader _files() must ignore _max/ and _inputs/ scratch directories.
            ws.write_text("_inputs/turn_1.txt", "archive")
            graded_files = [p.relative_to(ws.root).as_posix() for p in ev._files(ws.root)]
            self.assertEqual(graded_files, ["deliverable.py"])
            self.assertEqual(seen_attempts, {"attempt_1", "attempt_2", "attempt_3"})
            session = self.store.open(sid)
            self.assertEqual(session.rebuild_messages("solo")[1]["content"], "Build deliverable.py with ANSWER=42")
            self.assertNotIn("MAX MODE — PARALLEL VERIFICATION DOSSIER", session.events_path.read_text())
            core.shutdown()

    def test_ultra_max_runs_parallel_attempts_without_spurious_team_nudge(self):
        def respond(body):
            msgs = body["messages"]
            if "independent solvers working in parallel" in msgs[0]["content"]:
                return {"content": "Verified answer 9/13"}
            self.assertIn("MAX MODE — PARALLEL VERIFICATION DOSSIER", msgs[1]["content"])
            return {"content": "Confirmed 9/13 across all three independent attempts."}

        with FakeLlamaServer(respond=respond, n_slots=5) as fake:
            core = self._core(fake)
            sid = core.create_session("ultra-max", "ultra")["id"]
            core.send_message(sid, "Compute exact probability", effort="max", require_team=True)
            self.assertEqual(core.wait(sid, 30)["status"], "done")
            events = core.events(sid)
            self.assertFalse(any(e["type"] == "team_required_nudge" for e in events))
            ans = [e for e in events if e["type"] == "answer"][-1]
            self.assertEqual(ans["team"], ["attempt_1", "attempt_2", "attempt_3"])
            self.assertEqual(self.store.open(sid).rebuild_messages("main")[1]["content"], "Compute exact probability")
            core.shutdown()

    def test_cancelled_max_lead_drops_dossier_across_reopen_and_edit(self):
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def respond(body):
            msgs = body["messages"]
            text = msgs[-1]["content"]
            if "independent solvers working in parallel" in msgs[0]["content"]:
                return {"content": "PRIVATE-DRAFT-123"}
            if "PARALLEL VERIFICATION DOSSIER" in text:
                started.set()
                release.wait(5)
                return {"content": "Cancelled reply"}
            return {"content": "New reply"}

        with FakeLlamaServer(respond=respond, n_slots=5) as fake:
            core = self._core(fake)
            sid = core.create_session("cancel-lead", "solo")["id"]
            core.send_message(sid, "Original user request", effort="max")
            self.assertTrue(started.wait(5))
            core.stop(sid)
            release.set()
            self.assertEqual(core.wait(sid, 15)["status"], "stopped")
            core.shutdown()

            core = self._core(fake)
            self.addCleanup(core.shutdown)
            core.send_message(sid, "Follow-up request", effort="low")
            self.assertEqual(core.wait(sid, 15)["status"], "done")
            followup = fake.requests[-1]["body"]["messages"]
            self.assertIn("Original user request", [m["content"] for m in followup])
            self.assertNotIn("PRIVATE-DRAFT-123", str(followup))
            user_seq = next(e["seq"] for e in core.events(sid) if e["type"] == "user_message")
            core.edit_message(sid, user_seq, "Edited user request", effort="low")
            self.assertEqual(core.wait(sid, 15)["status"], "done")
            edited = fake.requests[-1]["body"]["messages"]
            self.assertEqual([m["content"] for m in edited if m["role"] == "user"], ["Edited user request"])
            core.shutdown()

    def test_long_prompt_scales_down_to_two_attempts(self):
        def respond(body):
            user = body["messages"][-1]["content"]
            return {"content": "Synth done" if "SYNTHESIS INSTRUCTIONS" in user else "Branch ok"}

        with FakeLlamaServer(respond=respond, n_slots=5) as fake:
            core = self._core(fake)
            sid = core.create_session("long-max", "quick")["id"]
            # ~55,000 estimated tokens (> 50,000 threshold, < 115,000 compaction)
            core.send_message(sid, "Long doc " + "a" * 165000, effort="max")
            self.assertEqual(core.wait(sid, 30)["status"], "done")
            wave, = [e for e in core.events(sid) if e["type"] == "wave_started"]
            self.assertEqual(wave["members"], ["attempt_1", "attempt_2"])
            core.shutdown()

    def test_stop_during_max_aborts_before_synthesis(self):
        started = threading.Event()
        gate = threading.Event()

        def respond(body):
            started.set()
            gate.wait(5.0)
            return {"content": "late"}

        with FakeLlamaServer(respond=respond, n_slots=5) as fake:
            core = self._core(fake)
            sid = core.create_session("stop-max", "quick")["id"]
            core.send_message(sid, "Hard question", effort="max")
            self.assertTrue(started.wait(5.0))
            core.stop(sid)
            gate.set()
            self.assertEqual(core.wait(sid, 15)["status"], "stopped")
            self.assertFalse(any(e["type"] == "answer" for e in core.events(sid)))
            core.shutdown()

    def test_frontend_slider_unlocks_max_and_renders_wave_summary(self):
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const mem = new Map();
const localStorage = { getItem: (k) => mem.has(k) ? mem.get(k) : null, setItem: (k, v) => mem.set(k, String(v)), removeItem: (k) => mem.delete(k) };
const node = () => ({
  children: [], dataset: {}, style: { setProperty() {} }, className: "", textContent: "", title: "",
  append(...children) { this.children.push(...children); },
  querySelector() { return node(); }, querySelectorAll() { return []; },
  setAttribute() {}, addEventListener() {},
  classList: { _s: new Set(), contains(c) { return this._s.has(c); }, toggle(c, on) { on === undefined ? (this._s.has(c) ? this._s.delete(c) : this._s.add(c)) : (on ? this._s.add(c) : this._s.delete(c)); }, add(c) { this._s.add(c); }, remove(c) { this._s.delete(c); } },
  insertBefore(child) { this.append(child); }
});
const labelEl = node();
const btnEl = node();
const document = {
  addEventListener() {}, createElement: node, createElementNS: node,
  querySelectorAll() { return []; },
  getElementById(id) { return id === "effort-label" ? labelEl : (id === "btn-effort" ? btnEl : node()); }
};
const context = vm.createContext({ document, localStorage, location: { hash: "" }, URLSearchParams, assert, labelEl });
const app = fs.readFileSync("web/app.js", "utf8");
vm.runInContext(app.slice(0, app.indexOf('$("new-session").addEventListener')), context);
vm.runInContext(`
  renderTeamTab = () => {};
  assert.equal(setEffort("max"), true);
  assert.equal(effortFor("ultra"), "max");
  assert.equal(labelEl.textContent, "Max");
  assert.equal(labelEl.classList.contains("is-max"), true);
  view = freshView("t");
  render({ type: "dispatch_accepted", members: [{ name: "attempt_1", effort: "xhigh", owns: [] }], subtitle: "3 independent attempts" });
  render({ type: "wave_finished", all_passed: true, team_checks: [], summary: "3/3 attempts finished · synthesizing final answer" });
  const foot = view.currentWave.node.children[view.currentWave.node.children.length - 1];
  assert.equal(foot.textContent, "✓ 3/3 attempts finished · synthesizing final answer");
`, context);
"""
        node = find_node_executable()
        if node is None:
            self.skipTest("Node is not installed")
        result = subprocess.run([node, "-e", script], cwd=ROOT, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
