"""Phase 1-4: the single-agent tool loop against a scripted fake model."""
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

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness import tools as T  # noqa: E402
from src.harness.agent_loop import AgentConfig, EventLog, _history_safe_call, compact_messages, run_agent  # noqa: E402
from src.harness.scheduler import estimate_prompt_tokens  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.harness.workspace import WorkspaceError  # noqa: E402
from src.harness.web_search import SearchHit, web_tools  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402

CALC = "def add(a, b):\n    return a + b\n"
GOOD_TEST = "import unittest\nfrom calc import add\n\nclass T(unittest.TestCase):\n    def test_add(self):\n" \
            "        self.assertEqual(add(2, 3), 5)\n"
BAD_TEST = GOOD_TEST.replace("5)", "6)")


def call(name, **args):
    return (name, json.dumps(args))


def scripted(steps):
    """Step i answers the request that already holds i assistant turns."""
    def respond(body):
        i = sum(1 for m in body["messages"] if m.get("role") == "assistant")
        step = steps[min(i, len(steps) - 1)]
        return {"reasoning": step.get("reasoning", f"step {i} thinking"), "content": step.get("content", ""),
                "tool_calls": step.get("calls", [])}
    return respond


def build_steps(test_source, final):
    return [
        {"calls": [call("update_todo", items=[{"text": "write calc", "status": "in_progress"},
                                              {"text": "test it", "status": "pending"}])]},
        {"content": f"```python\n{CALC}```\n", "calls": [call("write_file", path="calc.py", block=1)]},
        {"content": f"```python\n{test_source}```\n", "calls": [call("write_file", path="test_calc.py", block=1)]},
        {"calls": [call("run_tests", path="test_calc.py")]},
        {"content": final},
    ]


class AgentLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_with(self, steps, **cfg):
        with FakeLlamaServer(respond=scripted(steps)) as fake:
            client = DeepConfClient(fake.base_url, {})
            result = run_agent(client, "Write calc.py with add() and test it.", AgentConfig(**cfg),
                               base=self.base, task_id="t1")
            return result, [r["body"] for r in fake.requests if r["path"].startswith("/v1/chat")]

    def test_build_test_answer_with_host_ledger_and_event_log(self):
        result, bodies = self.run_with(build_steps(GOOD_TEST, "Built calc.py; 1 test passes."))
        self.assertEqual(result.status, "done", result.error)
        self.assertEqual(result.turns, 6)
        self.assertEqual((self.base / "t1/files/calc.py").read_text(), CALC)
        self.assertEqual(result.todo[0], {"text": "write calc", "status": "in_progress"})
        self.assertIn("run_tests test_calc.py: ok (ran 1, failures 0, errors 0)", result.ledger())
        events = EventLog.read(self.base / "t1/events.jsonl")
        kinds = [e["type"] for e in events]
        self.assertEqual(kinds[0], "task_started")
        self.assertEqual(kinds[-1], "task_finished")
        self.assertEqual(kinds.count("model_turn"), 6)
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))
        # cache discipline: same system prompt and tools every turn, history only ever appended to
        for prev, cur in zip(bodies, bodies[1:]):
            self.assertEqual(cur["tools"], bodies[0]["tools"])
            self.assertEqual(cur["messages"][:len(prev["messages"])], prev["messages"])
            self.assertNotIn("logprobs", cur)
        assistant = [m for m in bodies[-1]["messages"] if m["role"] == "assistant"]
        self.assertTrue(all(m["reasoning_content"].startswith("step") for m in assistant))
        tool_ids = [m["tool_call_id"] for m in bodies[-1]["messages"] if m["role"] == "tool"]
        call_ids = [c["id"] for m in assistant for c in m.get("tool_calls", [])]
        self.assertEqual(tool_ids, call_ids, "every call is answered, in order")

    def test_reasoning_budget_tapers_near_the_task_limit_and_leaves_room_to_answer(self):
        usage = [6000, 3905]

        def respond(body):
            turn = sum(m.get("role") == "assistant" for m in body["messages"])
            if turn < len(usage):
                return {"tool_calls": [call("list_files")], "n_content": usage[turn]}
            return {"content": "Finished", "n_content": 20}

        cfg = AgentConfig(max_turns=3, token_budget=14000, turn_max_tokens=12288, turn_reasoning_cap=3072,
                          turn_answer_reserve=4096)
        with FakeLlamaServer(respond=respond) as fake:
            result = run_agent(DeepConfClient(fake.base_url, {}), "Check files", cfg, base=self.base, task_id="budget")
            self.assertEqual(result.status, "done")
            self.assertEqual(result.charged_tokens, sum(usage) + 20)
            first, second, last = [r["body"] for r in fake.requests]
            self.assertEqual(first["reasoning_budget_tokens"], 3072)
            self.assertEqual(second["reasoning_budget_tokens"], 3072)
            self.assertGreater(last["reasoning_budget_tokens"], 1000)
            self.assertLess(last["reasoning_budget_tokens"], last["max_tokens"])
            self.assertEqual(last["max_tokens"] + 2047, 4095)

    def test_compaction_keeps_temporary_turn_context_in_requests_and_out_of_session_history(self):
        cfg = AgentConfig(compact_at_tokens=7500)
        old = "Opening contract rules\n" + "Original text. " * 1500
        new = "Apply the latest rule: verify the closing date."
        dossier = "Temporary verification notes\n" + "Candidate draft. " * 1000

        def respond(body):
            if body["messages"][-1]["role"] == "tool":
                return {"content": "Closing date verified"}
            return {"tool_calls": [call("list_files")]}

        with FakeLlamaServer(respond=respond) as fake, SessionStore(self.base).create("context", "solo") as session:
            sink = session.sink("solo")
            for index, (role, text) in enumerate((("system", cfg.system), ("user", old), ("assistant", "Understood"))):
                sink.emit("message", index=index, message={"role": role, "content": text})
            result = run_agent(DeepConfClient(fake.base_url, {}), new, cfg, workspace=session.workspace, log=sink,
                               history=session.rebuild_messages("solo"), turn_context=dossier)
            self.assertEqual(result.status, "done")
            self.assertTrue(any(e["type"] == "messages_replaced" for e in session.events()))
            self.assertEqual(session.workspace.read_text("_inputs/turn_1.txt"), old)
            first, second = [r["body"]["messages"] for r in fake.requests]
            self.assertEqual(first[-1]["content"], new + "\n\n" + dossier)
            self.assertEqual(second[:len(first)], first)
            history = session.rebuild_messages("solo")
            self.assertIn({"role": "user", "content": new}, history)
            self.assertEqual(history[-1]["content"], "Closing date verified")
            self.assertNotIn("Temporary verification notes", session.events_path.read_text())

    def test_long_followup_compacts_before_generation_and_keeps_full_answer(self):
        first = "Original contract\n" + "旧条款" * 9000 + "\nEnd of original contract"
        answer = "First ledger\n" + "reviewed line\n" * 400 + "EXACT-LEDGER-KEY"
        followup = "Amendment\n" + "新条款" * 7500
        steps = [{"content": answer}, {"content": "Compared"}]
        cfg = AgentConfig(compact_at_tokens=13500)
        with FakeLlamaServer(respond=scripted(steps)) as fake, SessionStore(self.base).create("long", "solo") as session:
            client = DeepConfClient(fake.base_url, {})
            first_result = run_agent(client, first, cfg, workspace=session.workspace, log=session.sink("solo"))
            self.assertEqual(first_result.answer, answer)
            self.assertFalse(any(e["type"] == "messages_replaced" for e in session.events()))
            history = session.rebuild_messages("solo")
            self.assertLessEqual(len(history) + 1, cfg.compact_keep_messages + 3)
            result = run_agent(client, followup, cfg, workspace=session.workspace, log=session.sink("solo"),
                               history=history)
            self.assertEqual(result.answer, "Compared")
            before, after = [r["body"] for r in fake.requests if r["path"].startswith("/v1/chat")]
            self.assertLessEqual(estimate_prompt_tokens(before["messages"], before["tools"]), cfg.compact_at_tokens)
            self.assertGreater(estimate_prompt_tokens([*history, after["messages"][-1]], after["tools"]),
                               cfg.compact_at_tokens)
            self.assertLess(estimate_prompt_tokens(after["messages"], after["tools"]), cfg.compact_at_tokens)
            self.assertEqual([m["role"] for m in after["messages"]], ["system", "user", "assistant", "user"])
            self.assertEqual(after["messages"][2]["content"], answer)
            self.assertEqual(after["messages"][3]["content"], followup)
            self.assertIn("_inputs/turn_1.txt", after["messages"][1]["content"])
            self.assertEqual(session.workspace.read_text("_inputs/turn_1.txt"), first)
            events = session.events()
            replacement, = [e for e in events if e["type"] == "messages_replaced"]
            self.assertEqual(replacement["reason"], "compaction")
            self.assertEqual(replacement["messages"], after["messages"])
            self.assertLess(replacement["seq"], [e for e in events if e["type"] == "model_turn"][-1]["seq"])
            self.assertEqual(session.rebuild_messages("solo")[:-1], after["messages"])

    def test_strong_compaction_is_stable_after_tools_and_archives_only_real_savings(self):
        system = {"role": "system", "content": "system"}
        user = {"role": "user", "content": "original text\n" + "x" * 16000}
        answer = {"role": "assistant", "content": "Some analysis"}
        current = {"role": "user", "content": "current text"}
        tool_call = {"role": "assistant", "tool_calls": [{"id": "read", "function": {"name": "read_file"}}]}
        tool_result = {"role": "tool", "tool_call_id": "read", "content": "y" * 8000}
        messages = [system, user, answer, current, tool_call, tool_result]
        todo = [{"text": "Check citations", "status": "pending"}]
        self.assertIsNone(compact_messages(messages, 8, todo))
        self.assertIsNone(compact_messages(messages[:2], 8, todo, target_tokens=100))
        workspace = mock.Mock()
        workspace.files.return_value = []
        workspace.write_text.side_effect = WorkspaceError("storage limit")
        condensed = compact_messages(messages, 8, todo, target_tokens=100, workspace=workspace)
        workspace.write_text.assert_called_once_with("_inputs/turn_1.txt", user["content"])
        self.assertEqual(condensed[2:], messages[2:])
        self.assertIn("Checklist now: [pending] Check citations", condensed[1]["content"])
        self.assertNotIn("saved to", condensed[1]["content"])
        self.assertIsNone(compact_messages(condensed, 8, todo, target_tokens=100, workspace=workspace))
        workspace.write_text.assert_called_once()
        short_prefix = [system, {**user, "content": "short question"}, answer, current, tool_call, tool_result]
        self.assertIsNone(compact_messages(short_prefix, 8, todo, target_tokens=100, workspace=workspace))

    def test_folding_current_tool_results_keeps_an_existing_summary_and_call_pairs(self):
        history = [{"role": "system", "content": "system"}, {"role": "user", "content": "x" * 14000},
                   {"role": "assistant", "content": "Ledger"}, {"role": "user", "content": "New question"}]
        condensed = compact_messages(history, 4, [], target_tokens=1000)
        self.assertIsNotNone(condensed)
        extended = list(condensed)
        for i in range(5):
            extended.extend([
                {"role": "assistant", "tool_calls": [{"id": str(i), "function": {"name": "read_file"}}]},
                {"role": "tool", "tool_call_id": str(i), "content": "y" * 2000},
            ])
        later = compact_messages(extended, 4, [], target_tokens=1000)
        self.assertEqual(later[:len(condensed)], condensed)
        self.assertEqual(later[-4:], extended[-4:])
        self.assertLess(estimate_prompt_tokens(later), estimate_prompt_tokens(extended))
        self.assertIsNone(compact_messages(later, 4, [], target_tokens=1000))

    def test_strong_compaction_keeps_medium_brief_and_opening_rules_on_overflow(self):
        brief = "SHARED BRIEF HEADER\n" + ("spec line\n" * 600) + "CRITICAL_END_RULE: RETURN_42"
        msgs = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": brief},
            {"role": "assistant", "content": "Initial draft", "reasoning_content": "r" * 18000},
            {"role": "user", "content": "COORDINATOR FEEDBACK: fix edge case"},
        ]
        condensed = compact_messages(msgs, 8, [], target_tokens=2000)
        self.assertIsNotNone(condensed)
        self.assertIn("SHARED BRIEF HEADER", condensed[1]["content"])
        self.assertIn("CRITICAL_END_RULE: RETURN_42", condensed[1]["content"])

        # Multi-turn digest overflow (>24K chars): keep Turn-1 house rules, latest turn, and archive refs without dupes.
        with SessionStore(self.base).create("overflow", "solo") as session:
            long_hist = [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "HOUSE-RULE-ALPHA: AUDIT_TAG=AURORA-7; BASE=1200"},
                {"role": "assistant", "content": "Acknowledged HOUSE-RULE-ALPHA."},
            ]
            for batch in range(1, 10):
                long_hist.append({"role": "user", "content": f"Batch {batch}\n" + ("log " * 4000)})
                long_hist.append({"role": "assistant", "content": f"Summary {batch}: " + ("detail " * 400) + f"END-{batch}"})
            long_hist.append({"role": "user", "content": "Final question"})
            first = compact_messages(long_hist, 8, [], workspace=session.workspace, target_tokens=5000)
            self.assertIsNotNone(first)
            digest1 = first[1]["content"]
            self.assertLessEqual(len(digest1), 24000)
            self.assertIn("HOUSE-RULE-ALPHA", digest1)
            self.assertIn("END-8", digest1)
            self.assertIn("_inputs/turn_3.txt", digest1)
            self.assertEqual(digest1.count("Archived source files:"), 1)

            # Second compaction pass on top of the already-compacted digest must not duplicate archive headers.
            second_hist = [*first, {"role": "assistant", "content": "Interim"},
                           {"role": "user", "content": "Extra batch\n" + ("more " * 5000)},
                           {"role": "assistant", "content": "Extra summary"},
                           {"role": "user", "content": "Followup 2"}]
            second = compact_messages(second_hist, 8, [], workspace=session.workspace, target_tokens=5000)
            self.assertIsNotNone(second)
            digest2 = second[1]["content"]
            self.assertIn("HOUSE-RULE-ALPHA", digest2)
            self.assertIn("_inputs/turn_3.txt", digest2)
            self.assertLessEqual(digest2.count("Archived source files:"), 1)

    def test_independent_file_and_web_reads_run_together_but_return_in_request_order(self):
        workspace = self.base / "t1/files"
        workspace.mkdir(parents=True)
        (workspace / "a.txt").write_text("FIRST FILE", encoding="utf-8")
        (workspace / "c.txt").write_text("LAST FILE", encoding="utf-8")
        barrier = threading.Barrier(3)
        web_finished = threading.Event()
        original = T.execute
        completion = []

        def tool(name, ctx, args):
            barrier.wait(2)
            if args["path"] == "a.txt":
                self.assertTrue(web_finished.wait(2))
            result = original(name, ctx, args)
            completion.append(args["path"])
            return result

        def search(query, **_):
            barrier.wait(2)
            completion.append(query)
            web_finished.set()
            return "test", [SearchHit("MIDDLE SEARCH", "https://example.com", "snippet")]

        steps = [{"calls": [call("read_file", path="a.txt"), call("web_search", query="search"),
                            call("read_file", path="c.txt")]}, {"content": "done"}]
        with mock.patch.object(T, "execute", side_effect=tool):
            result, bodies = self.run_with(steps, extra_tools=web_tools(searcher=search))
        self.assertEqual(result.status, "done")
        self.assertLess(completion.index("search"), completion.index("a.txt"))
        assistant = bodies[1]["messages"][2]
        tool_msgs = bodies[1]["messages"][3:]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], [c["id"] for c in assistant["tool_calls"]])
        for msg, marker in zip(tool_msgs, ("FIRST FILE", "MIDDLE SEARCH", "LAST FILE")):
            self.assertIn(marker, msg["content"])

    def test_default_call_limit_executes_six_and_skips_the_seventh(self):
        batch = [call("write_file", path=f"part{i}.txt", content="ok") for i in range(7)]
        result, bodies = self.run_with([{"calls": batch}, {"content": "done"}])
        self.assertEqual(result.status, "done")
        self.assertIn("[SKIPPED] at most 6 tool calls", bodies[1]["messages"][-1]["content"])
        self.assertEqual(len(result.evidence), 6)
        self.assertFalse((self.base / "t1/files/part6.txt").exists())

    def test_mixed_turn_runs_reads_and_writes_in_order(self):
        steps = [{"calls": [call("write_file", path="part.txt", content="first"),
                            call("read_file", path="part.txt"),
                            call("edit_file", path="part.txt", old="first", new="second"),
                            call("read_file", path="part.txt")]},
                 {"content": "done"}]
        result, bodies = self.run_with(steps)
        self.assertEqual(result.status, "done")
        self.assertEqual([item["tool"] for item in result.evidence], ["write_file", "read_file", "edit_file", "read_file"])
        tool_msgs = bodies[1]["messages"][3:]
        self.assertIn("first", tool_msgs[1]["content"])
        self.assertIn("second", tool_msgs[3]["content"])

    def test_identical_block_and_content_appear_once_in_history(self):
        block = "print('one copy')\n"
        steps = [{"content": f"```python\n{block}```",
                  "calls": [call("write_file", path="same.py", block=1, content=block),
                            call("write_file", path="different.py", block=1, content="literal")]},
                 {"content": "done"}]
        result, bodies = self.run_with(steps)
        self.assertEqual(result.status, "done")
        assistant = bodies[1]["messages"][2]
        args = [json.loads(c["function"]["arguments"]) for c in assistant["tool_calls"]]
        self.assertEqual(args, [{"path": "same.py", "block": 1},
                                {"path": "different.py", "block": 1, "content": "literal"}])
        self.assertEqual((self.base / "t1/files/same.py").read_text(), block)
        self.assertEqual((self.base / "t1/files/different.py").read_text(), "literal")

    def test_model_claiming_success_is_contradicted_by_the_ledger(self):
        result, _ = self.run_with(build_steps(BAD_TEST, "All tests pass!"))
        self.assertEqual(result.status, "done")
        self.assertEqual(result.answer, "All tests pass!")
        self.assertIn("run_tests test_calc.py: FAILED (ran 1, failures 1", result.ledger())

    def test_fumbled_call_gets_feedback_and_is_corrected(self):
        steps = [{"calls": [call("write_file", pth="calc.py", content=CALC)]},
                 {"calls": [call("write_file", path="calc.py", content=CALC)]},
                 {"content": "done"}]
        result, bodies = self.run_with(steps)
        self.assertEqual(result.status, "done")
        feedback = [m for m in bodies[1]["messages"] if m["role"] == "tool"][0]["content"]
        self.assertIn("missing required parameter 'path'", feedback)
        self.assertTrue((self.base / "t1/files/calc.py").exists())

    def test_call_written_as_text_is_recovered_into_a_real_call(self):
        text_call = ("<tool_call>\n<function=write_file>\n<parameter=path>\nnote.txt\n</parameter>\n"
                     "<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>")
        result, bodies = self.run_with([{"content": "Saving.\n" + text_call}, {"content": "saved"}])
        self.assertEqual(result.status, "done")
        self.assertEqual((self.base / "t1/files/note.txt").read_text(), "hello")
        assistant = [m for m in bodies[1]["messages"] if m["role"] == "assistant"][0]
        self.assertEqual(assistant["content"], "Saving.")
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "write_file")

    def test_repeated_thinking_only_calls_end_as_format_failure(self):
        thinking_call = "<tool_call>\n<function=list_files>\n</function>\n</tool_call>"
        result, bodies = self.run_with([{"reasoning": thinking_call, "content": "ok calling"}], max_format_retries=2)
        self.assertEqual(result.status, "format_failed")
        self.assertEqual(len(bodies), 3)
        self.assertIn("only inside your thinking", bodies[1]["messages"][-1]["content"])

    def test_forced_close_without_first_request_usage_records_an_estimate_and_ttft(self):
        def respond(body):
            if body["chat_template_kwargs"].get("enable_thinking") is False:
                return {"content": "Done."}
            return {"reasoning": "plan " * 800}

        with FakeLlamaServer(respond=respond) as fake:
            result = run_agent(DeepConfClient(fake.base_url, {}), "Answer after planning",
                               AgentConfig(turn_reasoning_cap=10), base=self.base, task_id="forced")
        self.assertEqual(result.status, "done")
        event = next(e for e in EventLog.read(self.base / "forced/events.jsonl") if e["type"] == "model_turn")
        self.assertTrue(event["forced_close"])
        self.assertTrue(event["prompt_tokens_estimated"])
        self.assertGreater(event["prompt_tokens"], 0)
        self.assertIsNone(event["cached_tokens"])
        self.assertGreaterEqual(event["ttft_s"], 0)
        self.assertLessEqual(event["ttft_s"], event["wall_s"])

    def test_turn_and_budget_limits(self):
        result, _ = self.run_with([{"calls": [call("list_files")]}], max_turns=3)
        self.assertEqual((result.status, result.turns), ("max_turns", 3))
        result, bodies = self.run_with([{"calls": [call("read_file", path="calc.py", start_line=i)]}
                                        for i in range(1, 41)], token_budget=40, max_turns=50)
        self.assertEqual(result.status, "budget")
        self.assertLessEqual(len(bodies), 40)
        self.assertTrue(all(b["max_tokens"] <= 40 for b in bodies))

    def test_large_turn_can_stop_while_reasoning_streams(self):
        for status in ("cancelled", "deadline"):
            with self.subTest(status=status), FakeLlamaServer(respond=lambda _: {
                    "reasoning": "thinking " * 1500, "chunk_delay": 0.02}) as fake:
                cancel = threading.Event()
                received = threading.Event()

                class ObservedClient(DeepConfClient):
                    def generate_trajectory(self, messages, **kwargs):
                        def progress(_event):
                            received.set()
                            if status == "cancelled":
                                cancel.set()
                        return super().generate_trajectory(messages, progress_cb=progress, **kwargs)

                start = time.monotonic()
                result = run_agent(ObservedClient(fake.base_url, {}), "think", AgentConfig(deadline_s=1.5),
                                   cancel=cancel, base=self.base)
                self.assertTrue(received.is_set())
                self.assertEqual((result.status, result.turns), (status, 1))
                self.assertLess(time.monotonic() - start, 4)
                self.assertEqual(fake.requests[0]["body"]["max_tokens"], 20480)

    def test_effort_is_validated(self):
        with self.assertRaises(ValueError):
            run_agent(None, "x", AgentConfig(effort="medium"), base=self.base)
        with self.assertRaises(ValueError):
            run_agent(None, "x", AgentConfig(first_turn_effort="medium"), base=self.base)
        with self.assertRaises(ValueError):
            run_agent(None, "x", AgentConfig(first_turn_reasoning_cap=0), base=self.base)

    def test_first_turn_effort_and_cap_apply_only_to_turn_1(self):
        steps = [{"calls": [call("list_files")]}, {"content": "done"}]
        result, bodies = self.run_with(steps, effort="xhigh", first_turn_effort="high", first_turn_reasoning_cap=2048)
        self.assertEqual(result.status, "done")
        self.assertEqual(len(bodies), 2)
        self.assertEqual(bodies[0]["chat_template_kwargs"]["reasoning_effort"], "high")
        self.assertEqual(bodies[1]["chat_template_kwargs"]["reasoning_effort"], "xhigh")

        # Turn-1 reasoning cap triggers early forced close on turn 1 (even past native grace window) while turn 2 keeps the full cap
        def respond_caps(body):
            msgs = body["messages"]
            if msgs[-1]["role"] == "assistant":
                return {"reasoning": "", "content": "", "tool_calls": [call("list_files")]}
            if any(m["role"] == "tool" for m in msgs):
                return {"reasoning": "detail " * 100, "content": "done"}
            return {"reasoning": "plan " * 100, "content": "", "tool_calls": [call("list_files")]}

        with FakeLlamaServer(respond=respond_caps) as fake:
            res = run_agent(DeepConfClient(fake.base_url, {}), "Go.",
                            AgentConfig(turn_reasoning_cap=4096, first_turn_reasoning_cap=20),
                            base=self.base, task_id="cap_t1")
            self.assertEqual(res.status, "done")
            events = EventLog.read(self.base / "cap_t1/events.jsonl")
            turns = [e for e in events if e["type"] == "model_turn"]
            self.assertEqual(len(turns), 2)
            self.assertTrue(turns[0]["forced_close"])
            self.assertFalse(turns[1]["forced_close"])


class HistorySafeCallTests(unittest.TestCase):
    """Overnight 2026-12-08: a write_file cut off by the output limit left broken JSON in the history; the server
    then refused every later request (HTTP 500) and the task died. Broken arguments must not be sent back."""

    def test_cut_off_arguments_become_empty_object(self):
        broken = {"id": "c1", "type": "function",
                  "function": {"name": "write_file", "arguments": '{"path":"a.html","content":"<!DOCTYPE'}}
        safe = _history_safe_call(broken)
        self.assertEqual(safe["id"], "c1")
        self.assertEqual(safe["function"]["name"], "write_file")
        self.assertEqual(json.loads(safe["function"]["arguments"]), {})
        self.assertIn("<!DOCTYPE", broken["function"]["arguments"])  # the original is untouched

    def test_valid_arguments_pass_through(self):
        ok = {"id": "c2", "type": "function", "function": {"name": "list_files", "arguments": '{"path":"."}'}}
        self.assertIs(_history_safe_call(ok), ok)


if __name__ == "__main__":
    unittest.main()
