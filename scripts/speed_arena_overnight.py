#!/usr/bin/env python3
"""Temperature-gated, repeatable speed and memory trials on the local Mac."""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import speed_arena_v2 as arena
from src.backend.watchdog import capture_memory_snapshot
from src.verifiers.sandbox import run_python_sandboxed

MAIN = ("plain", "ngram_mod", "draft_mtp_n2", "draft_dflash2_q4km_n3")
DRAFTS = ("draft_dflash2_q4km_n3", "draft_dflash2_q4km_n2",
          "draft_dflash2_q4km_n5", "draft_dflash2_n3")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
DEFAULT = "ngram_mod"
PHASES = {"preflight": 25, "main": 120, "drafts": 165, "holdout": 210,
          "long": 325, "sustained": 400, "finish": 440}
STOP = threading.Event()

CODE_TASKS = (
    ("intervals", "Return inclusive integer intervals merged when overlapping or touching. "
     "Accept an unsorted iterable of valid (start, end) pairs and do not mutate its input.",
     "assert intervals([(8, 10), (1, 3), (4, 4), (7, 9)]) == [(1, 4), (7, 10)]\n"
     "assert intervals([]) == []\nassert intervals(iter([(-2, -1), (0, 2)])) == [(-2, 2)]"),
    ("rolling_max", "Return a list with the maximum of each complete window of width k, in O(n). "
     "Return [] if k is nonpositive or larger than the list.",
     "assert rolling_max([1, 3, 1, -1, 5, 5], 3) == [3, 3, 5, 5]\n"
     "assert rolling_max([-2, -3], 1) == [-2, -3]\nassert rolling_max([1], 0) == []\n"
     "assert rolling_max([], 2) == []\nassert rolling_max([1], 2) == []"),
    ("topological", "Given n and directed edges (a,b) meaning a precedes b, return the lexicographically "
     "smallest topological order of nodes 0..n-1, or None on a cycle. Allow duplicate edges.",
     "assert topological(4, [(0, 2), (0, 2), (1, 2)]) == [0, 1, 2, 3]\n"
     "assert topological(2, [(0, 1), (1, 0)]) is None\nassert topological(0, []) == []\n"
     "assert topological(3, [(2, 0)]) == [1, 2, 0]"),
    ("decode_runs", "Decode a sequence of (value, count) pairs into a flat list. "
     "Skip zero counts and raise ValueError for any negative count.",
     "assert decode_runs([('a', 2), ('b', 0), ('c', 1)]) == ['a', 'a', 'c']\n"
     "assert decode_runs(iter([(4, 1)])) == [4]\nassert decode_runs([]) == []\n"
     "try:\n    decode_runs([('x', -1)])\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError()"),
    ("first_gap", "Given an unsorted iterable of nonnegative integers, return the smallest missing "
     "nonnegative integer in linear time. Duplicates are allowed.",
     "assert first_gap([3, 1, 2, 0, 1]) == 4\nassert first_gap([]) == 0\n"
     "assert first_gap(iter([0, 2, 2, 4])) == 1"),
    ("balanced", "Return whether the brackets (), [], {} match and nest correctly. Ignore other characters.",
     "assert balanced('a({[]})') is True\nassert balanced('([)]') is False\n"
     "assert balanced(']') is False\nassert balanced('(') is False\nassert balanced('') is True"),
    ("minimum_hops", "Given a nonempty list where entry i is the maximum forward jump from i, "
     "return the minimum jumps from index 0 to the last index, or None if unreachable. Use O(n) time.",
     "assert minimum_hops([2, 3, 1, 1, 4]) == 2\nassert minimum_hops([3, 2, 1, 0, 4]) is None\n"
     "assert minimum_hops([0]) == 0\nassert minimum_hops([2, 0, 0]) == 1"),
    ("keep_last", "Given a stream of hashable items, keep only the last occurrence of each value "
     "and return the survivors in input order.",
     "assert keep_last(['a', 'b', 'a', 'c', 'b']) == ['a', 'c', 'b']\n"
     "assert keep_last(iter([2, 2, 1])) == [2, 1]\nassert keep_last([]) == []"),
)
PROSE_TASKS = (
    "Explain why a small town might change the opening hours of its library. Give an original example "
    "in three short paragraphs and say what evidence would change your mind.",
    "写四段短文，讲一个社区为什么把空置店面改成共享修理铺。要有一个具体人物和一个意料之外的取舍。",
    "Explain two reasons a bike shop might stock fewer bicycle models. Include one concrete counterexample.",
    "写一份给第一次参观博物馆的朋友的短指南，讲怎么在一小时内既看懂一件作品，又留出自由探索的时间。",
    "Write a practical note on making a neighborhood emergency phone tree. Contrast a useful safeguard with a source of confusion.",
    "写一个原创新片段。两个人在车站争论该等下一班还是走路，用动作交代两个人分别在担心什么。",
    "Explain how a restaurant could test a simpler menu. Use a detailed example and address a plausible tradeoff.",
    "给社区公园提一个低预算夏季降温方案，讲明 2 个具体做法和一个需要实地验证的假设。",
)
MATH_TASKS = ((347, 3, 5, 7), (682, 4, 7, 11), (913, 3, 8, 5), (1249, 6, 7, 13),
              (473, 3, 7, 11), (827, 5, 9, 7), (1138, 4, 9, 13), (1567, 5, 7, 11))


def clock_text():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def append_row(path, data):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(data, ensure_ascii=False) + "\n")


def spec(question, *, cap, effort="off", **grading):
    return {"messages": [{"role": "user", "content": question}], "max_tokens": cap,
            "reasoning_effort": effort, **grading}


def short_set(index):
    fn, description, checks = CODE_TASKS[index]
    prefix = f"Replace this placeholder with a complete implementation.\n```python\ndef {fn}(*args):\n    raise NotImplementedError\n```\n"
    limit, left, right, excluded = MATH_TASKS[index]
    expected = sum((n % left == 0 or n % right == 0) and n % excluded != 0 for n in range(1, limit + 1))
    return {
        "code": spec(f"{prefix}Implement the Python function named {fn}. {description} "
                     "Return a fenced Python code block with the full implementation.", cap=650, checks=checks),
        "math": spec(f"How many integers from 1 to {limit} inclusive are divisible by {left} or {right}, "
                     f"but not by {excluded}? Use inclusion-exclusion and integer division without listing "
                     "individual values. Explain briefly, then write FINAL: <number> on its own line.",
                     cap=900, effort="low", reasoning_budget_tokens=384, expected_number=expected),
        "prose": spec(PROSE_TASKS[index], cap=640),
        "fixed_prose": spec(PROSE_TASKS[index] + "\n请写一篇比平时更长的初稿。", cap=256, ignore_eos=True),
        "parallel_prose": spec(PROSE_TASKS[(index + 3) % len(PROSE_TASKS)], cap=500),
    }


def long_set(index, *, demo=False):
    code = f"ORBIT-{[4187, 7294, 6831][index]}"
    depth = [0.22, 0.51, 0.82][index]
    prefix = "档案中的唯一【获批变更】列出闸门最终启用日期和核验代号。请仅给出这两个值。\n\n"
    rows = []
    size = 0
    target = 3500 if demo else 32000
    while size < target:
        row = (f"流水编号{len(rows)+10000}，港区{len(rows)%17+1}。本班复核水位、备品封签和两处接线端，"
               "巡查组回报记录已归档。本条为例行检查，无审批结论。值班员交接后记录玻璃窗密封情况、"
               f"照明时段以及对讲机电池余量，当前表格校验号为{len(rows)*271%99991:05d}。\n")
        rows.append(row)
        size += len(row)
    date = f"2041-08-{17 + index}"
    rows.insert(int(len(rows) * depth), f"【获批变更】闸门最终启用日期为 {date}，核验代号为 {code}。\n")
    question = prefix + "".join(rows) + "\n请给出【获批变更】的最终启用日期和核验代号。"
    return spec(question, cap=120, expected_text=[date, code], input_chars=len(question), depth=depth)


def grade(result, prompt):
    if not result.get("ok") or result.get("finish_reason") != "stop":
        return None
    content = result.get("content", "")
    if "expected_number" in prompt:
        answer = re.findall(r"FINAL\s*[:：]\s*\**\s*(\d+)", content, flags=re.I)
        return bool(answer) and int(answer[-1]) == prompt["expected_number"]
    if "expected_text" in prompt:
        return all(value in content for value in prompt["expected_text"])
    if "checks" in prompt:
        code = re.search(r"```(?:python|py)?[^\S\n]*\n(.*?)```", content, re.S | re.I)
        if not code:
            return False
        result = run_python_sandboxed(code[1] + "\n" + prompt["checks"], timeout_s=3)
        return result.ok
    return None


def read_host():
    row = arena.read_thermal_snapshot()
    for label, command, pattern in (
        ("gpu_pct", ("/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-l", "-w", "0"),
         r'"Device Utilization %"\s*=\s*(\d+)'),
        ("ac", ("/usr/bin/pmset", "-g", "batt"), r"AC Power|Battery Power"),
        ("low_power", ("/usr/bin/pmset", "-g"), r"lowpowermode\s+(\d+)"),
    ):
        try:
            out = subprocess.check_output(command, text=True, timeout=3)
            match = re.search(pattern, out)
            row[label] = (match[0] == "AC Power" if label == "ac" else int(match[1])) if match else None
        except (OSError, subprocess.SubprocessError):
            row[label] = None
    row.update(time=clock_text(), monotonic=time.monotonic(), cpu_load=os.getloadavg()[0])
    return row


def cooldown_ready(rows, reference, gpu_limit, stable_s):
    if not rows:
        return False
    cutoff = rows[-1]["monotonic"] - stable_s
    relevant = [r for r in rows if r["monotonic"] >= cutoff]
    prior = next((r for r in reversed(rows) if r["monotonic"] < cutoff), None)
    if prior is None and rows[-1]["monotonic"] - rows[0]["monotonic"] < stable_s:
        return False
    if prior and prior["monotonic"] < relevant[0]["monotonic"]:
        relevant.insert(0, prior)
    if any(b["monotonic"] - a["monotonic"] > 16 for a, b in zip(relevant, relevant[1:])):
        return False
    good = all(r["thermal_level"] == 0 and r["virtual_temp_c"] is not None and
               abs(r["virtual_temp_c"] - reference) <= 2 and r["ac"] is True and r["low_power"] == 0
               and r["gpu_pct"] is not None and r["gpu_pct"] <= gpu_limit for r in relevant)
    return good and relevant[-1]["virtual_temp_c"] - relevant[0]["virtual_temp_c"] <= 1


def safety_reason(sample, last, thermal, paging_streak):
    if sample.pressure_level is None:
        return "memory_pressure_unreadable"
    # Shared rule (rules audit 2026-12-12): the old "warn level >= 2 or free < 8%" stopped 10 trials with 0 swap.
    reason = arena.memory_stop_reason(sample.free_pct, swapping=paging_streak >= 1, pressure_level=sample.pressure_level)
    if reason:
        return "memory_pressure: " + reason
    if paging_streak >= 2 or sample.swap_used_mib - last.swap_used_mib > 384:
        return "sustained_or_rapid_swap"
    if thermal.get("thermal_level") in (2, 3):
        return "high_thermal_pressure"
    if thermal.get("ac") is False or thermal.get("low_power") not in (None, 0):
        return "power_mode_changed"
    return None


class ActiveMonitor:
    def __init__(self, directory, server, deadline, start_thermal):
        self.directory = directory
        self.server = server
        self.deadline = deadline
        self.thermal = start_thermal
        self.done = threading.Event()
        self.reason = None
        self.lowest = None
        self.swap_written = 0.0
        self.peak_temp = start_thermal.get("virtual_temp_c")
        self.thread = threading.Thread(target=self.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()

    def halt(self, reason):
        self.reason = reason
        try:
            append_row(self.directory / "telemetry.jsonl", {"time": clock_text(), "stop": reason})
        finally:
            process = self.server.proc
            if process and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def run(self):
        next_thermal = time.monotonic()
        last = None
        paging_streak = 0
        missing = 0
        try:
            while not self.done.is_set():
                tick = time.monotonic()
                if STOP.is_set() or tick >= self.deadline:
                    return self.halt("stopped" if STOP.is_set() else "time_budget")
                if tick >= next_thermal:
                    self.thermal = read_host()
                    temp = self.thermal["virtual_temp_c"]
                    missing = missing + 1 if (
                        temp is None or self.thermal["thermal_level"] is None
                        or self.thermal["ac"] is None or self.thermal["low_power"] is None
                    ) else 0
                    if temp is not None:
                        self.peak_temp = temp if self.peak_temp is None else max(temp, self.peak_temp)
                    append_row(self.directory / "telemetry.jsonl", {"thermal": self.thermal})
                    next_thermal = tick + 10
                process = self.server.proc
                snap = capture_memory_snapshot(process.pid if process else None)
                self.lowest = snap.free_pct if self.lowest is None else min(self.lowest, snap.free_pct)
                if last is not None:
                    written = (snap.swapout_pages - last.swapout_pages) * snap.page_size / 1024**2
                    if written < 0:
                        return self.halt("swap_counter_reset")
                    self.swap_written += written
                    paging_streak = paging_streak + 1 if written > 0 and snap.swap_used_mib >= last.swap_used_mib else 0
                append_row(self.directory / "telemetry.jsonl",
                           {"memory": snap.to_dict(), "swap_written_mib": self.swap_written})
                reason = safety_reason(snap, last or snap, self.thermal, paging_streak)
                if reason or missing >= 2:
                    return self.halt(reason or "thermal_or_power_unreadable")
                last = snap
                self.done.wait(max(0.0, 2 - (time.monotonic() - tick)))
        except Exception as exc:
            self.halt(f"telemetry_error: {type(exc).__name__}: {exc}")


class Run:
    def __init__(self, args):
        self.args = args
        self.demo = bool(args.dry_run)
        self.out = args.out_dir
        self.out.mkdir(parents=True, exist_ok=False)
        self.started_at = args.started_at or clock_text()
        elapsed = (datetime.now().astimezone() - datetime.fromisoformat(args.started_at)).total_seconds() if args.started_at else 0
        self.started = time.monotonic() - max(0, elapsed)
        self.last_release = 0.0
        self.reference = None
        self.gpu_limit = None
        self.samples = []
        self.tries = []
        self.skips = []
        self.phase = "preflight"
        self.arm_name = None
        self.arms = {a.name: a for a in arena.default_arms()}
        self.paths = arena.resolved_paths()
        self.scale = 1 if not self.demo else 0.001
        self.hard_deadline = self.started + (450 * 60 - 45) * self.scale

    def status(self, state, **extra):
        data = {"started": self.started_at, "updated": clock_text(), "elapsed_s": round(time.monotonic() - self.started),
                "state": state, "phase": self.phase, "arm": self.arm_name, "trials_recorded": len(self.tries),
                "dry_run": self.demo, "reference_c": self.reference, "gpu_idle_limit_pct": self.gpu_limit, **extra}
        atomic_json(self.out / "status.json", data)

    def idle_sample(self):
        sample = read_host()
        self.samples.append(sample)
        append_row(self.out / "cooldown.jsonl", sample)
        return sample

    def calibrate(self):
        if self.demo:
            self.reference = 35.0
            self.gpu_limit = 40
            return
        good = []
        end = min(self.phase_deadline("preflight") - 180, time.monotonic() + 900)
        while not STOP.is_set() and time.monotonic() < end:
            row = self.idle_sample()
            if (row["thermal_level"] == 0 and row["virtual_temp_c"] is not None
                    and row["gpu_pct"] is not None and row["ac"] is True and row["low_power"] == 0):
                good.append(row)
            else:
                good.clear()
            if good:
                usable = [r for r in good if r["monotonic"] >= row["monotonic"] - 310]
                if usable[-1]["monotonic"] - usable[0]["monotonic"] >= 295:
                    ref = statistics.median(r["virtual_temp_c"] for r in usable)
                    gpu = sorted(r["gpu_pct"] for r in usable)
                    limit = min(55, max(20, gpu[int((len(gpu) - 1) * 0.8)] + 10))
                    if cooldown_ready(usable, ref, limit, 60):
                        self.reference, self.gpu_limit = ref, limit
                        return
            self.status("calibrating", latest=row)
            STOP.wait(10)
        raise RuntimeError("未取得稳定、插电且后台空闲的温度基线")

    def phase_deadline(self, phase):
        return min(self.hard_deadline, self.started + PHASES[phase] * 60 * self.scale)

    def cool(self, launch_by):
        if self.demo:
            return {"virtual_temp_c": self.reference}
        start = time.monotonic()
        while not STOP.is_set() and time.monotonic() < launch_by:
            row = self.idle_sample()
            waited = time.monotonic() - self.last_release
            current_rows = [r for r in self.samples if r["monotonic"] >= self.last_release]
            if waited >= 180 and cooldown_ready(current_rows, self.reference, self.gpu_limit, 60):
                return row
            self.status("extended_cooling" if time.monotonic() - start >= 600 else "cooling",
                        latest=row, since_release_s=round(waited) if self.last_release else None)
            STOP.wait(min(10, max(0, launch_by - time.monotonic())))
        return None

    def trial(self, name, block, kind, index, gpu_lock, *, arm=None, duration_s=0):
        self.arm_name = name
        limit = self.phase_deadline(self.phase)
        if self.demo:
            launch_by = limit
        else:
            launch_by = limit - {"anchor": 45, "short": 230, "long": 300, "sustained": duration_s + 60}[kind]
        thermal = self.cool(launch_by)
        if thermal is None:
            self.skips.append({"phase": self.phase, "block": block, "arm": name, "reason": "cooldown_or_budget"})
            self.status("trial_skipped", last_skip=self.skips[-1])
            return
        directory = self.out / f"{len(self.tries)+1:02d}_{self.phase}_{block}_{name}"
        directory.mkdir()
        arm = self.arms[name] if arm is None else arm
        record = {"phase": self.phase, "arm": name, "block": block, "kind": kind, "index": index,
                  "time": clock_text(), "settings": asdict(arm), "temperature_at_start": thermal,
                  "directory": directory.name, "results": {}, "endurance_batches": []}
        self.status("running", trial=directory.name, latest=thermal)
        self.tries.append(record)
        atomic_json(directory / "result.json", record)
        draft = arena._resolve_arm_draft(arm, self.paths)
        log = directory / "server.log"
        started = time.monotonic()
        monitor = None
        try:
            if self.demo:
                self.work(record, directory, self.args.dry_run, {"Content-Type": "application/json"},
                          limit, None, duration_s)
            else:
                watchdog = arena.standard_watchdog()
                server = arena.IsolatedLlamaServer(
                    ctx_size=arm.ctx_size, parallel=arm.parallel, kv_type=arm.kv_type,
                    ctx_checkpoints=arm.checkpoints, checkpoint_min_step=arm.checkpoint_min_step,
                    cache_idle_slots=arm.cache_idle_slots, spec_type=arm.spec_type,
                    spec_draft_model=draft, spec_draft_n_max=arm.spec_draft_n_max, prio=arm.prio,
                    log_verbosity=4, prevent_sleep=True, extra_args=["--cache-ram", str(arm.cache_ram_mib)],
                    log_path=log, watchdog=watchdog, gpu_lock=gpu_lock,
                )
                monitor = ActiveMonitor(directory, server, limit, thermal)
                with monitor:
                    with server:
                        record["startup_s"] = round(time.monotonic() - started, 2)
                        self.work(record, directory, server.base_url, server.headers, limit, monitor, duration_s)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            self.last_release = time.monotonic()
            record["elapsed_s"] = round(self.last_release - started, 2)
            if monitor:
                record.update(stop_reason=monitor.reason, min_free_pct=monitor.lowest,
                              swap_written_mib=round(monitor.swap_written, 2), peak_virtual_temp_c=monitor.peak_temp,
                              temperature_at_end=read_host())
            record["metal"] = matrix_evidence(log)
            atomic_json(directory / "result.json", record)
            self.status("trial_saved", trial=directory.name, stop_reason=record.get("stop_reason"),
                        error=record.get("error"))
            self.report("running")

    def work(self, record, directory, url, headers, deadline, monitor, duration_s):
        def can_run():
            return not STOP.is_set() and time.monotonic() < deadline and not (monitor and monitor.reason)

        def query(prompt, slot):
            if not can_run():
                return {"ok": False, "error": "trial_stopped"}
            return arena.run_completion(url, headers, prompt, id_slot=slot,
                                        timeout_s=min(180, max(1, deadline - time.monotonic())))

        def save(label, prompt, answer):
            # Persist the response before running its grader.
            record["results"][label] = answer
            atomic_json(directory / "result.json", record)
            answer["grade"] = grade(answer, prompt)
            atomic_json(directory / "result.json", record)
            self.status("running", trial=directory.name, last_workload=label,
                        latest=monitor.thermal if monitor else None)

        def parallel(tag, jobs):
            t0 = time.monotonic()
            answers = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                pending = {pool.submit(query, prompt, slot): (label, prompt)
                           for slot, (label, prompt) in enumerate(jobs)}
                for future in as_completed(pending):
                    label, prompt = pending[future]
                    answer = future.result()
                    answers.append(answer)
                    record["results"][f"{tag}_{label}"] = answer
                    atomic_json(directory / "result.json", record)
            elapsed = time.monotonic() - t0
            # Grading outside this timed span avoids stealing CPU from live requests.
            for (label, prompt) in jobs:
                answer = record["results"][f"{tag}_{label}"]
                save(f"{tag}_{label}", prompt, answer)
            return {"wall_s": round(elapsed, 3), "ok": all(a.get("ok") for a in answers),
                    "all_natural_finish": all(a.get("finish_reason") == "stop" for a in answers),
                    "max_wall_s": max(a.get("wall_s", 0) for a in answers),
                    "max_first_content_s": max((a.get("first_content_s") or 0 for a in answers)),
                    "aggregate_tok_s": round(sum(a.get("gen_tokens", 0) for a in answers) / max(elapsed, 0.001), 2)}

        index = record["index"]
        kind = record["kind"]
        if kind == "long":
            for n in range(3):
                if not can_run():
                    break
                prompt = long_set((n + index) % 3, demo=self.demo)
                save(f"cold_read_{(n + index) % 3}", prompt, query(prompt, n))
            return
        suite = short_set(index % 8)
        if kind == "sustained":
            end = min(deadline, time.monotonic() + duration_s)
            batch = 0
            while can_run() and time.monotonic() < end:
                suite = short_set((index + batch) % 8)
                jobs = [(k, suite[k]) for k in ("code", "math", "prose", "parallel_prose")]
                batch += 1
                stats = parallel(f"batch{batch:02d}", jobs)
                record["endurance_batches"].append(stats)
                atomic_json(directory / "result.json", record)
                if not stats["ok"]:
                    break
            return
        if kind == "anchor":
            save("fixed_prose", suite["fixed_prose"], query(suite["fixed_prose"], 0))
            if record["phase"] == "preflight" and can_run():
                save("math_smoke", suite["math"], query(suite["math"], 1))
            return
        for j, key in enumerate(("code", "math", "prose", "fixed_prose")):
            if not can_run():
                return
            save(key, suite[key], query(suite[key], j % 4))
        if can_run():
            jobs = [(k, suite[k]) for k in ("code", "math", "prose", "parallel_prose")]
            record["parallel"] = parallel("four", jobs)
            atomic_json(directory / "result.json", record)

    def report(self, state):
        # Keep full answers, per-round pairing and telemetry in each trial directory.
        rows = []
        for trial in self.tries:
            row = {k: v for k, v in trial.items() if k != "results"}
            row["results"] = {name: {k: v for k, v in result.items() if k not in {"content", "reasoning"}}
                              for name, result in trial["results"].items()}
            rows.append(row)
        atomic_json(self.out / "report.json", {"state": state, "started": self.started_at,
                    "updated": clock_text(), "dry_run": self.demo, "trials": rows, "skips": self.skips,
                    "reference_c": self.reference, "gpu_idle_limit_pct": self.gpu_limit,
                    "comparison": {phase: comparisons(self.tries, phase=phase) for phase in ("main", "holdout")},
                    "rollup": rollup(self.tries)})
        lines = ["# 夜间速度擂台", "", f"- 状态 {state}，记录 {len(rows)} 组，跳过 {len(self.skips)} 组",
                 f"- 温度参考 {self.reference}°C，空闲显卡占用门槛 {self.gpu_limit}%",
                 "", "| 阶段 | 轮次 | 方案 | 定长吐字 | 四路总速 | 内存最低% | 新增换页 MiB | 状态 |",
                 "|---|---|---|---:|---:|---:|---:|---|"]
        for row in rows:
            fixed = row["results"].get("fixed_prose", {}).get("gen_tok_s", "—")
            four = (row.get("parallel") or {}).get("aggregate_tok_s", "—")
            reason = row.get("error") or row.get("stop_reason") or "已存档"
            lines.append(f'| {row["phase"]} | {row["block"]} | {row["arm"]} | {fixed} | {four} | '
                         f'{row.get("min_free_pct", "—")} | {row.get("swap_written_mib", "—")} | {reason} |')
        lines += ["", "完整答案和逐秒读数见各组目录，配对比较见 report.json。", ""]
        temp = self.out / "SUMMARY.md.tmp"
        temp.write_text("\n".join(lines), encoding="utf-8")
        temp.replace(self.out / "SUMMARY.md")

    def schedule(self, gpu_lock):
        self.calibrate()
        self.trial("plain", "initial", "anchor", 0, gpu_lock)
        for phase, pool, indices in (("main", MAIN, range(4)),
                                      ("drafts", DRAFTS, (1, 0))):
            self.phase = phase
            for block, order_index in enumerate(indices):
                order = ORDERS[order_index] if phase == "main" or not block else ORDERS[1][::-1]
                for item in order:
                    self.trial(pool[item], f"r{block+1}", "short", block, gpu_lock)
        self.phase = "holdout"
        candidate = choose_candidate(self.tries)
        for block in range(4):
            order = (DEFAULT, candidate) if block % 2 == 0 else (candidate, DEFAULT)
            for name in order:
                self.trial(name, f"r{block+1}", "short", block + 4, gpu_lock)
        self.phase = "long"
        formats = ("q4_0", "q8_0", "f16", "bf16")
        for block, order in enumerate((formats, tuple(reversed(formats)))):
            for memory in order:
                name = f"{memory}_131k"
                arm = replace(self.arms[DEFAULT], name=name, kv_type=memory, ctx_size=131072)
                self.trial(name, f"r{block+1}", "long", block, gpu_lock, arm=arm)
        for memory in ("q4_0", "q8_0"):
            name = f"{memory}_196k"
            arm = replace(self.arms[DEFAULT], name=name, kv_type=memory, ctx_size=196608)
            self.trial(name, "deployment", "long", 2, gpu_lock, arm=arm)
        self.phase = "sustained"
        duration = 720 if not self.demo else 0.04
        for block, name in enumerate((DEFAULT, candidate, candidate, DEFAULT)):
            self.trial(name, f"pair{block//2+1}", "sustained", 4 + block//2, gpu_lock, duration_s=duration)
        self.phase = "finish"
        self.trial("plain", "final", "anchor", 0, gpu_lock)
        if not self.demo:
            # Use spare time for paired sustained confirmation without splitting a new pair across the deadline.
            block = 0
            while not STOP.is_set() and self.phase_deadline("finish") - time.monotonic() >= 2 * (duration + 330):
                order = (candidate, DEFAULT) if block % 2 == 0 else (DEFAULT, candidate)
                block += 1
                for name in order:
                    self.trial(name, f"confirm{block}", "sustained", 4 + block % 2, gpu_lock, duration_s=duration)


def matrix_evidence(log):
    if not log.exists():
        return {}
    capability, named = [], []
    with log.open(encoding="utf-8", errors="replace") as file:
        for line in file:
            if "has tensor" in line.lower():
                capability.append(line.strip())
            if re.search(r"kernel_(?:flash_attn|mul_mat)\S*tensor", line, re.I):
                named.append(line.strip())
    return {"capability_lines": capability[:12], "named_kernels": named[:12],
            "verified_dispatch": bool(any(re.search(r"\b(?:dispatch(?:ed|ing)?|execut(?:ed|ing))\b", line, re.I)
                                          for line in named))}


def usable(row):
    return not row.get("error") and not row.get("stop_reason") and row.get("swap_written_mib", 0) == 0


def comparisons(trials, *, phase="main"):
    blocks = defaultdict(dict)
    for trial in trials:
        if trial["phase"] == phase:
            blocks[trial["block"]][trial["arm"]] = trial
    paired = {}
    for block, arms in blocks.items():
        reference = arms.get(DEFAULT)
        if not reference or not usable(reference):
            continue
        for name, row in arms.items():
            if name == DEFAULT or not usable(row):
                continue
            fixed = row["results"].get("fixed_prose", {})
            ref_fixed = reference["results"].get("fixed_prose", {})
            parallel = row.get("parallel") or {}
            ref_parallel = reference.get("parallel") or {}
            if not fixed.get("ok") or not ref_fixed.get("ok") or fixed.get("gen_tokens") != ref_fixed.get("gen_tokens"):
                continue
            if not parallel.get("ok") or not ref_parallel.get("ok"):
                continue
            notes = {
                "block": block,
                "fixed_speed_ratio": round(fixed["gen_tok_s"] / max(ref_fixed["gen_tok_s"], 0.001), 4),
                "four_speed_ratio": round(parallel["aggregate_tok_s"] / max(ref_parallel["aggregate_tok_s"], 0.001), 4),
                "four_last_ratio": round(parallel["max_wall_s"] / max(ref_parallel["max_wall_s"], 0.001), 4),
                "grades": {k: row["results"].get(k, {}).get("grade") for k in ("code", "math")},
                "natural_completion": (
                    all(row["results"].get(k, {}).get("finish_reason") == "stop" and
                        reference["results"].get(k, {}).get("finish_reason") == "stop"
                        for k in ("code", "math", "prose"))
                    and parallel.get("all_natural_finish") is True
                    and ref_parallel.get("all_natural_finish") is True
                ),
                "body_equal": {k: row["results"].get(k, {}).get("ok") is True and
                               reference["results"].get(k, {}).get("ok") is True and
                               row["results"][k].get("content") == reference["results"][k].get("content")
                               for k in ("code", "math", "prose")},
            }
            paired.setdefault(name, []).append(notes)
    return paired


def choose_candidate(trials):
    data = comparisons(trials)
    plausible = [(name, rows) for name, rows in data.items() if name != "plain" and len(rows) >= 2]
    if not plausible:
        return "draft_mtp_n2"
    return max(plausible, key=lambda option: (
        min(statistics.median(r["fixed_speed_ratio"] for r in option[1]),
            statistics.median(r["four_speed_ratio"] for r in option[1])),
        sum(all(r["grades"].values()) for r in option[1]),
    ))[0]


def rollup(trials):
    groups = defaultdict(list)
    for row in trials:
        groups[(row["phase"], row["arm"])].append(row)
    result = []
    for (phase, arm), rows in groups.items():
        workloads = defaultdict(list)
        for row in rows:
            for name, answer in row["results"].items():
                if not name.startswith(("four_", "batch")):
                    workloads[name].append(answer)
        def values(key):
            return [row[key] for row in rows if row.get(key) is not None]
        result.append({
            "phase": phase, "arm": arm, "trials": len(rows),
            "errors_or_stops": sum(bool(r.get("error") or r.get("stop_reason")) for r in rows),
            "lowest_free_pct": min(values("min_free_pct"), default=None),
            "peak_swap_written_mib": max(values("swap_written_mib"), default=None),
            "peak_virtual_temp_c": max(values("peak_virtual_temp_c"), default=None),
            "verified_matrix_dispatch": any(r.get("metal", {}).get("verified_dispatch") for r in rows),
            "workloads": {
                name: {"observations": len(records),
                       "completed": sum(r.get("finish_reason") == "stop" for r in records),
                       "grade_passes": sum(r.get("grade") is True for r in records),
                       "grade_failures": sum(r.get("grade") is False for r in records),
                       "generated_tok_s": [r["gen_tok_s"] for r in records if r.get("ok")],
                       "prompt_tok_s": [r["prompt_tok_s"] for r in records if r.get("ok")],
                       "completed_wall_s": [r["wall_s"] for r in records if r.get("finish_reason") == "stop"]}
                for name, records in workloads.items()
            },
        })
    return result


def write_verdict(out):
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    report_path = out / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    trials = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(out.glob("[0-9]*_*/result.json"))]
    state = status["state"] if status["state"] == "interrupted" else report.get("state", status["state"])
    lines = ["# 夜间速度擂台结论", "", f"开始 {status['started']}，最后状态 {state}。",
             f"已落盘 {len(trials)} 组，因时间或冷却跳过 {len(report.get('skips', []))} 组。",
             "", "## 默认档是否有足够证据更换", ""]
    holdout = comparisons(trials, phase="holdout")
    if not holdout:
        lines.append("新题复赛尚无完整、可比较的记录。")
    anchors = {row["block"]: row["results"].get("fixed_prose", {}) for row in trials if row["kind"] == "anchor"}
    early, late = anchors.get("initial", {}), anchors.get("final", {})
    drift = None
    if early.get("ok") and late.get("ok") and early["gen_tokens"] == late["gen_tokens"] and early["gen_tok_s"]:
        drift = late["gen_tok_s"] / early["gen_tok_s"] - 1
        lines.append(f"首尾裸跑同题速度变化 {drift:+.1%}。")
    else:
        lines.append("首尾裸跑复核未完成。")
    for name, pairs in holdout.items():
        gain = statistics.median(r["fixed_speed_ratio"] for r in pairs) - 1
        last = max(r["four_last_ratio"] for r in pairs) - 1
        reasons = []
        if len(pairs) < 4:
            reasons.append("有效新题配对少于四轮")
        if drift is None or abs(drift) > 0.05:
            reasons.append("裸跑速度漂移缺记录或超出 5%")
        if gain < 0.10 or sum(r["fixed_speed_ratio"] > 1 for r in pairs) < 3:
            reasons.append("定长吐字优势未达 10% 或四轮中少于三轮同向")
        if last > 0.05:
            reasons.append("至少一轮四路最慢请求增加超过 5%")
        if any(not all(r["grades"].values()) for r in pairs):
            reasons.append("代码或数学有错题或未完成")
        if any(not r["natural_completion"] for r in pairs):
            reasons.append("至少一轮自然答题碰到输出上限或提前中断")
        if any(not all(r["body_equal"].values()) for r in pairs):
            reasons.append("短题正文未逐字一致")
        for arm in (DEFAULT, name):
            runs = [r for r in trials if r["phase"] == "sustained" and r["arm"] == arm]
            if len(runs) < 2 or any(not usable(r) or not r["endurance_batches"] or
                                    not all(b["ok"] for b in r["endurance_batches"]) for r in runs):
                reasons.append(f"{arm} 缺无中止且无新增硬盘换页的完整长跑")
        lines.append(f"- {name} 对当前默认档有 {len(pairs)} 轮有效新题配对。定长吐字中位数 {gain:+.1%}，"
                     f"四路最慢请求最大变化 {last:+.1%}。")
        lines.append("  暂不切换，原因是" + "、".join(reasons) + "。" if reasons else
                     "  已通过本轮门槛，部署前可复核各轮原始答复。")
    lines += ["", "## 草稿细调和长文成绩", "",
              "| 阶段和配置 | 组数 | 定长吐字中位数 | 四路中位数 | 长文读入中位数 | 长文答对 | 最低空闲内存 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rollup(trials):
        phase, arm = row["phase"], row["arm"]
        if phase not in {"main", "drafts", "long", "sustained"}:
            continue
        workloads = row["workloads"]
        short = workloads.get("fixed_prose", {}).get("generated_tok_s", [])
        long = [rec for label, rec in workloads.items() if label.startswith("cold_read_")]
        long_speed = [value for rec in long for value in rec["prompt_tok_s"]]
        hits = f'{sum(rec["grade_passes"] for rec in long)}/{sum(rec["observations"] for rec in long)}' if long else "—"
        four = []
        for trial in trials:
            if trial["phase"] == phase and trial["arm"] == arm:
                for batch in trial["endurance_batches"] + [trial.get("parallel") or {}]:
                    if batch.get("ok"):
                        four.append(batch["aggregate_tok_s"])
        show = lambda values: f"{statistics.median(values):.2f}" if values else "—"
        lines.append(f'| {phase} / {arm} | {row["trials"]} | {show(short)} | {show(four)} | '
                     f'{show(long_speed)} | {hits} | {row["lowest_free_pct"] if row["lowest_free_pct"] is not None else "—"} |')
    matrix = [r["directory"] for r in trials if r.get("metal", {}).get("verified_dispatch")]
    lines += ["", "显卡专用矩阵加速的实际调用证据见 " + ", ".join(matrix) + "。" if matrix else
              "M5 专用矩阵加速仍待确认，本轮日志未提供实际调用证据。", ""]
    for trial in trials:
        stop = trial.get("error") or trial.get("stop_reason")
        if stop:
            lines.append(f'- {trial["directory"]} 中止或报错，{stop}。')
    for skip in report.get("skips", []):
        lines.append(f'- {skip["phase"]} {skip["block"]} {skip["arm"]} 因冷却或时间预算未启动。')
    lines += ["", "原始数据见 [report.json](report.json)，各组目录另有完整答案与采样记录。", ""]
    temp = out / f".VERDICT.{os.getpid()}.tmp"
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(out / "VERDICT.md")


def watch_existing(out, pid):
    terminal = {"blocked", "completed", "completed_with_gaps", "stopped", "interrupted"}
    while not STOP.is_set():
        status_path = out / "status.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        report_path = out / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        if status["state"] in terminal and report.get("state") in terminal:
            if (out / "VERDICT.md").exists():
                return 0
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            if status["state"] not in terminal:
                atomic_json(status_path, {**status, "state": "interrupted", "updated": clock_text(),
                                          "error": "试验进程在正常收尾前退出，完整结果留在各组目录"})
            write_verdict(out)
            return 1
        STOP.wait(15)
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--dry-run", metavar="LOCAL_FAKE_SERVER")
    parser.add_argument("--watch-pid", type=int, metavar="ARENA_PID")
    parser.add_argument("--started-at", help="retain the original overall deadline after a pilot restart (ISO with timezone)")
    args = parser.parse_args(argv)
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: STOP.set())
    if args.watch_pid:
        return watch_existing(args.out_dir, args.watch_pid)
    run = Run(args)
    state = "completed"
    run.status("starting")
    try:
        if args.dry_run:
            run.schedule(None)
        else:
            atomic_json(run.out / "preflight.json", arena.collect_host_diagnostics())
            with arena.LMStudioCoordinator() as coordinator:
                run.schedule(coordinator.gpu_lock)
    except Exception as exc:
        state = "blocked"
        print(f"{type(exc).__name__}: {exc}", flush=True)
        run.status(state, error=str(exc))
    else:
        gaps = run.skips or any(r.get("error") or r.get("stop_reason") for r in run.tries)
        state = "stopped" if STOP.is_set() else ("completed_with_gaps" if gaps else state)
        run.status(state)
    finally:
        run.report(state)
        write_verdict(run.out)
    return int(state == "blocked")


if __name__ == "__main__":
    raise SystemExit(main())
