"""Phase 2-4: shared slot scheduler, context-pool ledger and memory gears."""
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import DeepConfClient  # noqa: E402
from src.harness.agent_loop import AgentConfig
from src.harness.team import SUB_TURN_MAX_TOKENS
from src.harness.core import HarnessCore  # noqa: E402
from src.harness.scheduler import MemoryGovernor, ScheduledClient, SlotScheduler  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.server.runtime import ModelRuntime, RuntimeSettings, Started  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402


class FakeLLM:
    """Records concurrency and the slot each call was pinned to."""

    def __init__(self, seconds=0.3):
        self.seconds = seconds
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.slots = []

    def generate_trajectory(self, messages, **kwargs):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.slots.append((kwargs.get("branch_id"), kwargs.get("id_slot")))
        time.sleep(self.seconds)
        with self.lock:
            self.active -= 1
        return "ok"


def run_parallel(client_for, names, max_tokens=100):
    threads = [threading.Thread(target=lambda n=n: client_for(n).generate_trajectory(
        [{"role": "user", "content": "x"}], branch_id=n, max_tokens=max_tokens)) for n in names]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)


class SlotTests(unittest.TestCase):
    def test_reserved_coordinator_slot_is_never_used_by_workers(self):
        llm = FakeLLM()
        sched = SlotScheduler(4, 65536)
        self.assertEqual(sched.reserve("s1:main"), 0)
        run_parallel(lambda n: ScheduledClient(sched, llm, f"s1:{n}"), ["sub1", "sub2", "sub3", "sub4"])
        self.assertEqual(llm.peak, 3, "4 slots with one reserved: 3 workers at a time, the 4th waits")
        self.assertNotIn(0, [slot for _, slot in llm.slots])
        ScheduledClient(sched, llm, "s1:main").generate_trajectory([], branch_id="main", max_tokens=10)
        self.assertEqual(llm.slots[-1], ("main", 0))
        sched.release_reservation("s1:main")
        self.assertEqual(sched.snapshot()["reserved"], {})

    def test_five_slots_run_four_workers_beside_the_coordinator(self):
        llm = FakeLLM()
        sched = SlotScheduler(5, 131072)
        sched.reserve("s1:main")
        run_parallel(lambda n: ScheduledClient(sched, llm, f"s1:{n}"), ["a", "b", "c", "d"])
        self.assertEqual(llm.peak, 4)

    def test_large_turns_fit_five_slots_with_realistic_prompts(self):
        sched = SlotScheduler(5, 196608)
        sched.reserve("main")
        # Hold all leases together. Each gets both its prompt estimate and its entire output allowance.
        deadline = time.monotonic() + 2
        main = sched.acquire("main", 12000 + AgentConfig().turn_max_tokens, deadline=deadline)
        workers = [sched.acquire(f"sub{i}", 8000 + SUB_TURN_MAX_TOKENS, deadline=deadline) for i in range(4)]
        self.assertTrue(all([main, *workers]))
        self.assertEqual(sched.snapshot()["booked_tokens"], 175072)
        self.assertLessEqual(sched.snapshot()["booked_tokens"], sched.budget)
        for lease in [main, *workers]:
            sched.release(lease)

    def test_queued_deadline_and_single_call_context_limit(self):
        sched = SlotScheduler(1, 1000)
        held = sched.acquire("other", 10)
        client = ScheduledClient(sched, FakeLLM(), "waiting")
        result = client.generate_trajectory([], max_tokens=32768, deadline_monotonic=time.monotonic() + 0.1)
        self.assertEqual(result.abort_reason, "deadline_exceeded")
        self.assertEqual(sched.snapshot()["waiting"], 0)
        sched.release(held)
        with FakeLlamaServer() as fake:
            client = ScheduledClient(sched, DeepConfClient(fake.base_url, {}), "alone")
            client.generate_trajectory([], max_tokens=32768)
            self.assertEqual(fake.requests[0]["body"]["max_tokens"], sched.budget - 64)

    def test_cannot_reserve_the_last_shared_slot(self):
        sched = SlotScheduler(2, 1000)
        sched.reserve("a:main")
        with self.assertRaises(RuntimeError):
            sched.reserve("b:main")
        self.assertIsNone(sched.reserve("b:main", allow_shared=True))
        self.assertEqual(sched.snapshot()["reserved"], {0: "a:main"})

    def test_scheduler_refits_the_reasoning_budget_after_context_clamps_output(self):
        sched = SlotScheduler(1, 1000)
        prompt = [{"role": "user", "content": "x" * 2400}]
        with FakeLlamaServer(n_slots=1, respond=lambda _: {"content": "done"}) as fake:
            llm = DeepConfClient(fake.base_url, {}, native_text_reasoning=True)
            result = ScheduledClient(sched, llm, "s:quick").generate_trajectory(
                prompt, max_tokens=4095, reasoning_cap=2048, answer_budget_on_force=2047)
            self.assertEqual(result.content, "done")
            req, = fake.requests
            self.assertEqual(req["body"]["max_tokens"], 36)
            self.assertEqual(req["body"]["reasoning_budget_tokens"], 18)

    def test_agents_return_to_their_previous_slot(self):
        llm = FakeLLM(0.01)
        sched = SlotScheduler(4, 65536)
        for _ in range(3):
            ScheduledClient(sched, llm, "s:solo").generate_trajectory([], branch_id="solo", max_tokens=10)
            ScheduledClient(sched, llm, "t:solo").generate_trajectory([], branch_id="other", max_tokens=10)
        mine = {slot for name, slot in llm.slots if name == "solo"}
        self.assertEqual(len(mine), 1, "same agent, same slot: its cached prompt is reused")

    def test_four_workers_keep_separate_slots_across_turns_and_release_them(self):
        sched = SlotScheduler(5, 196608)
        self.assertEqual(sched.reserve("s:main"), 0)
        for _ in range(3):
            for i in range(1, 5):
                lease = sched.acquire(f"s:sub{i}", 100, kind="sub")
                self.assertEqual(lease.slot, i)
                sched.release(lease)

        # All four shared slots are warm. Touch #1, then evict the least recently used (#2).
        lease = sched.acquire("s:sub1", 100, kind="sub")
        sched.release(lease)
        newcomer = sched.acquire("t:sub", 100, kind="sub")
        self.assertEqual(newcomer.slot, 2)
        sched.release(newcomer)
        sched.release_session("s")
        reclaimed = sched.acquire("u:sub", 100, kind="sub")
        self.assertEqual(reclaimed.slot, 3)
        sched.release(reclaimed)

    def test_quick_jumps_waiting_subs_and_aged_sub_goes_first(self):
        for aged in (False, True):
            with self.subTest(aged=aged), mock.patch("src.harness.scheduler.PRIORITY_AGING_S",
                                                      0.05 if aged else 60):
                waits = {key: threading.Event() for key in ("sub", "quick")}
                sched = SlotScheduler(1, 2000, on_event=lambda kind, data:
                                      waits[data["key"]].set() if kind == "waiting" else None)
                held = sched.acquire("held", 1)
                order = []

                def call(key):
                    lease = sched.acquire(key, 1, kind=key, deadline=time.monotonic() + 3)
                    if lease is not None:
                        order.append(key)
                        sched.release(lease)

                sub = threading.Thread(target=call, args=("sub",))
                sub.start()
                self.assertTrue(waits["sub"].wait(1))
                if aged:
                    time.sleep(0.12)
                quick = threading.Thread(target=call, args=("quick",))
                quick.start()
                self.assertTrue(waits["quick"].wait(1))
                sched.release(held)
                sub.join(3)
                quick.join(3)
                self.assertEqual(order, ["sub", "quick"] if aged else ["quick", "sub"])

    def test_heavy_sub_yields_while_quick_runs(self):
        entered_queue = threading.Event()
        sched = SlotScheduler(2, 196608, on_event=lambda kind, data:
                              entered_queue.set() if kind == "waiting" and "quick chat" in data["reason"] else None)
        quick = sched.acquire("q", 100, kind="quick")
        results = []
        worker = threading.Thread(target=lambda: results.append(sched.acquire(
            "s:sub", 26000, kind="sub", prompt_tokens=18000, deadline=time.monotonic() + 2)))
        worker.start()
        self.assertTrue(entered_queue.wait(1))
        self.assertEqual(sched.snapshot()["busy"], [quick.slot])
        sched.release(quick)
        worker.join(2)
        self.assertEqual(len(results), 1)
        self.assertIsNotNone(results[0])
        sched.release(results[0])

    def test_four_25k_prompts_start_without_cutting_output_limit(self):
        sched = SlotScheduler(5, 196608)
        sched.reserve("s:main")
        full_booking = []
        barrier = threading.Barrier(4, action=lambda: full_booking.append(sched.snapshot()["booked_tokens"]))
        requests = []

        class ConcurrentLLM:
            def generate_trajectory(self, messages, **kwargs):
                requests.append((kwargs["id_slot"], kwargs["max_tokens"]))
                barrier.wait(2)
                return sched.snapshot()["booked_tokens"]

        messages = [{"role": "user", "content": "x" * ((25000 - 64) * 3)}]
        result = []

        def run_worker(index):
            client = ScheduledClient(sched, ConcurrentLLM(), f"s:{index}", kind="sub")
            result.append(client.generate_trajectory(messages, max_tokens=SUB_TURN_MAX_TOKENS,
                                                     deadline_monotonic=time.monotonic() + 3))

        threads = [threading.Thread(target=run_worker, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(4)
        self.assertEqual(sorted(requests), [(slot, SUB_TURN_MAX_TOKENS) for slot in range(1, 5)])
        self.assertEqual(len(result), 4)
        self.assertEqual(full_booking, [4 * (25000 + 8192)])
        self.assertEqual(sched.snapshot()["booked_tokens"], 0)

    def test_context_pool_keeps_room_for_at_least_one_full_length_answer(self):
        sched = SlotScheduler(3, 10000)
        held = sched.acquire("first", 3000, extra_output=4000)
        waiting = sched.acquire("second", 3500, extra_output=2000, deadline=time.monotonic() + 0.05)
        self.assertIsNone(waiting, "soft bookings fit, but a full length answer would exceed capacity")
        sched.release(held)
        self.assertIsNotNone(sched.acquire("second", 3500, extra_output=2000))

    def test_context_pool_ledger_limits_concurrency(self):
        llm = FakeLLM()
        sched = SlotScheduler(4, 10000, headroom=1.0)
        run_parallel(lambda n: ScheduledClient(sched, llm, f"s:{n}"), ["a", "b", "c", "d"], max_tokens=4000)
        self.assertEqual(llm.peak, 2, "two 4k bookings fit in a 10k pool, a third does not")

    def test_cancel_while_waiting(self):
        sched = SlotScheduler(1, 1000)
        held = sched.acquire("s:a", 10)
        cancel = threading.Event()
        threading.Timer(0.3, cancel.set).start()
        t0 = time.monotonic()
        tr = ScheduledClient(sched, FakeLLM(), "s:b").generate_trajectory([], branch_id="b", max_tokens=5,
                                                                          cancel_event=cancel)
        self.assertLess(time.monotonic() - t0, 2)
        self.assertTrue(tr.aborted)
        self.assertEqual(tr.abort_reason, "sibling_early_exit")
        sched.release(held)


class GearTests(unittest.TestCase):
    def test_gears_follow_real_memory_shortage_with_hysteresis(self):
        reading = {"v": (25, time.monotonic())}
        gov = MemoryGovernor(lambda: reading["v"])

        def at(free, **extras):
            reading["v"] = (free, time.monotonic(), extras)
            return gov.limit()[0]
        self.assertIsNone(at(13, level=2), "13% free under the kernel's warn level is normal: no cap")
        self.assertIsNone(at(14, level=2, compress_mib_s=3.0), "light compression is not paging")
        self.assertEqual(at(14, level=2, swapout_mib_s=5.0), 2, "swapping: at most 2")
        self.assertEqual(at(14, compress_mib_s=80.0), 2, "heavy compression: at most 2")
        self.assertEqual(at(7), 1, "under 8% free: at most 1")
        self.assertEqual(at(20, level=4), 0, "critical pressure: no new calls")
        self.assertEqual(at(9), 0, "first better sample")
        self.assertEqual(at(9), 1, "second shifts up one gear only")
        self.assertEqual(at(9), 1, "leaving the low-memory gear needs 11%")
        self.assertEqual(at(9), 1)
        self.assertEqual(at(11), 1)
        self.assertEqual(at(11), 2)
        self.assertEqual(at(11), 2)
        self.assertIsNone(at(11))

    def test_snapshot_refreshes_without_requests_and_resets_after_runtime_reload(self):
        reading = {"value": (14, time.monotonic(), {"swapout_mib_s": 2})}

        @contextmanager
        def launch(settings, log_dir):
            yield Started(FakeLLM(), sample=lambda: reading["value"])

        runtime = ModelRuntime(RuntimeSettings(), launch)
        self.addCleanup(runtime.release)
        sched = SlotScheduler(5, 196608, governor=MemoryGovernor(runtime.memory_sample,
                                                               model_state=runtime.scheduler_model_state))
        self.assertIsNone(sched.snapshot()["gear"])
        runtime.start()
        self.assertIsNotNone(runtime.wait_client(timeout=2))
        self.assertEqual(sched.snapshot()["gear"], 1)
        reading["value"] = (30, time.monotonic())
        self.assertEqual(sched.snapshot()["gear"], 1)
        self.assertEqual(sched.snapshot()["gear"], 1, "polling twice is still one sample")
        reading["value"] = (30, time.monotonic())
        self.assertEqual(sched.snapshot()["gear"], 0)
        reading["value"] = (7, time.monotonic())
        self.assertEqual(sched.snapshot()["gear"], 2)
        self.assertEqual(runtime.release()["state"], "offline")
        self.assertIsNone(sched.snapshot()["gear"])
        reading["value"] = (30, time.monotonic())
        runtime.start()
        self.assertIsNotNone(runtime.wait_client(timeout=2))
        self.assertEqual(sched.snapshot()["gear"], 0, "new model starts with the current reading")

    def test_reason_has_no_live_numbers(self):
        reading = {"v": (9, time.monotonic(), {})}
        gov = MemoryGovernor(lambda: reading["v"])
        first = gov.limit()[1]
        reading["v"] = (8, time.monotonic(), {})
        self.assertEqual(gov.limit()[1], first)

    def test_old_two_field_readings_still_work(self):
        self.assertIsNone(MemoryGovernor(lambda: (14, time.monotonic())).limit()[0])
        self.assertEqual(MemoryGovernor(lambda: (7, time.monotonic())).limit()[0], 1)
        self.assertIsNone(MemoryGovernor(lambda: (9, time.monotonic())).limit()[0], "9% alone is not short (12-12 audit)")

    def test_missing_or_stale_reading_allows_no_new_calls(self):
        self.assertEqual(MemoryGovernor(lambda: None).limit()[0], 0)
        self.assertEqual(MemoryGovernor(lambda: (50, time.monotonic() - 60)).limit()[0], 0)

    def test_low_memory_holds_new_calls_but_never_interrupts_running_ones(self):
        reading = {"v": (30, time.monotonic())}
        events = []
        sched = SlotScheduler(4, 65536, governor=MemoryGovernor(lambda: reading["v"]),
                              on_event=lambda k, d: events.append((k, d)))
        running = sched.acquire("s:a", 10)
        reading["v"] = (7, time.monotonic())  # under 8%: one call in flight, so s:b waits
        result = {}
        waiter = threading.Thread(target=lambda: result.setdefault("lease", sched.acquire("s:b", 10)))
        waiter.start()
        time.sleep(0.6)
        self.assertNotIn("lease", result, "below 10% no new call starts")
        self.assertIn(running.slot, sched.snapshot()["busy"], "the running call keeps its slot")
        self.assertTrue(any(k == "waiting" and "memory gear" in d["reason"] for k, d in events))
        for _ in range(4):  # two clear samples per gear, two gears up from "under 10%"
            reading["v"] = (30, time.monotonic())
            time.sleep(0.3)
        waiter.join(5)
        self.assertIn("lease", result)
        sched.release(running)
        sched.release(result["lease"])


class CoreIntegrationTests(unittest.TestCase):
    def test_sessions_share_one_scheduler_and_waits_are_logged(self):
        with tempfile.TemporaryDirectory() as tmp, FakeLlamaServer() as fake:
            sched = SlotScheduler(1, 65536)
            core = HarnessCore(DeepConfClient(fake.base_url, {}), SessionStore(Path(tmp) / "ws"), scheduler=sched)
            self.addCleanup(core.shutdown)
            ids = [core.create_session(f"q{i}", "quick")["id"] for i in range(3)]
            for sid in ids:
                core.send_message(sid, "hello")
            for sid in ids:
                self.assertEqual(core.wait(sid, 30)["status"], "done")
            slots = [r["body"].get("id_slot") for r in fake.requests if r["path"].startswith("/v1/chat")]
            self.assertEqual(slots, [0, 0, 0], "every call was pinned to the scheduler's slot")
            granted = [e for sid in ids for e in core.events(sid) if e["type"] == "scheduler"
                       and e["event"] == "slot_granted"]
            self.assertEqual(len(granted), 3)


if __name__ == "__main__":
    unittest.main()
