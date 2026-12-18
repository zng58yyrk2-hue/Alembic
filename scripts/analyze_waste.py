#!/usr/bin/env python3
"""Read-only snapshot of harness events. Print aggregates, never prompt or file contents."""
from __future__ import annotations

import ast
import json
import re
import statistics
import sys
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.harness.reread_stats import reread_waste

LOCAL = timezone(timedelta(hours=8))
LIMITS = {"max_turns", "budget", "deadline", "deadline_exceeded"}
WRITES = {"write_file", "edit_file", "assemble_files", "save_block"}
SIGNATURES = {(196608, 5): "balanced 形状", (131072, 2): "turbo 形状", (65536, 2): "vision 形状"}


def read_rows(path, end):
    invalid = 0
    with path.open("rb") as stream:
        while stream.tell() < end:
            line = stream.readline(end - stream.tell())
            if not line or not line.endswith(b"\n"):
                invalid += 1
                break
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    invalid += 1
                    continue
                if isinstance(row, dict):
                    yield row
                else:
                    invalid += 1
    if invalid:
        yield {"type": "_invalid_lines", "count": invalid}


def seconds(row):
    return row.get("wall_s") or 0


def date(ts):
    return datetime.fromtimestamp(ts, LOCAL).date().isoformat()


def examples(group, amount=3):
    return dict(group.most_common(amount))


def service_periods():
    """Only verified start/stop pairs. Shape alone cannot authenticate an actual profile."""
    path = ROOT / "eval/results/gpu_lease_tx.jsonl"
    if not path.exists():
        return []
    starts = {}
    periods = []
    for row in read_rows(path, path.stat().st_size):
        details = row.get("details") or {}
        if "server_pid" not in details or "ts" not in row:
            continue
        key = row.get("tx_id"), details["server_pid"]
        ts = datetime.fromisoformat(row["ts"]).replace(tzinfo=LOCAL).timestamp()
        if row["event"] == "server_started":
            shape = SIGNATURES.get((details.get("ctx_size"), details.get("parallel")))
            starts[key] = (ts, shape if details.get("kv_type") == "q4_0" else None)
        elif row["event"] == "server_stopped_verified" and key in starts:
            start, shape = starts.pop(key)
            periods.append((start, ts + 1, shape))
    return periods


def profile(a, b, periods):
    declared = b.get("profile") or b.get("runtime_profile")
    if declared in {"balanced", "turbo", "vision"}:
        earlier = a.get("profile") or a.get("runtime_profile")
        return f"{declared}（事件明记）" if earlier in (None, declared) else "期间换档"
    start, end = a["ts"] - seconds(a), b["ts"]
    matches = [shape for left, right, shape in periods if left <= start and end <= right]
    return matches[0] if len(matches) == 1 and matches[0] else "无法可靠认档"


def annotate(rows):
    """Scope repeated turn numbers by same session exchange, role and task start."""
    exchange = 0
    task_ids = Counter()
    started = defaultdict(deque)
    for row in rows:
        kind = row["type"]
        if kind == "user_message":
            exchange += 1
        role = row.get("role") or row.get("agent") or "unknown"
        pair = exchange, role
        if kind == "task_started":
            task_ids[pair] += 1
        row["_scope"] = (*pair, task_ids[pair])
        if kind in ("tool_started", "tool_finished"):
            key = (row["_scope"], row.get("turn"), row.get("tool"), row.get("call_id"))
            if kind == "tool_started":
                started[key].append(row.get("arguments") or {})
            elif started[key]:
                row["_args"] = started[key].popleft()


def arguments(row):
    args = row.get("_args") or {}
    return args if isinstance(args, dict) else {}


def path_arg(row):
    path = arguments(row).get("path") or (row.get("data") or {}).get("path")
    return path.removeprefix("./") if isinstance(path, str) else None


def recovery_target(row):
    args = arguments(row)
    if row["tool"] == "fetch_url":
        return args.get("url") if isinstance(args.get("url"), str) else None
    return path_arg(row)


def failures(row):
    tool, data = row["tool"], row.get("data") or {}
    refused = data.get("refused")
    output = row.get("output") or ""
    if tool == "edit_file" and (match := re.search(r"old text occurs (\d+) times?", str(refused or output))):
        return [f"old text occurs {match[1] if match[1] == '0' else 'multiple'} times"]
    if tool == "check_web" and data.get("failed"):
        return [str(check) for check in data["failed"]]
    if tool == "run_tests" and data.get("summary") and not refused:
        return ["测试已运行但有失败或错误"]
    if tool == "run_python" and not refused:
        matches = re.findall(r"(?m)^([A-Za-z][A-Za-z0-9]*(?:Error|Exception))(?::|$)", output)
        return [matches[-1] if matches else str(data.get("status") or "Python 未返回分类")]
    if tool in ("spawn_subagents", "send_back") and not refused:
        return ["子任务未全部通过"]
    if tool == "check_visual" and not refused:
        problems = (data.get("pixels") or {}).get("problems") or []
        return ["画面空白或可见性异常" if problems else "页面脚本错误" if data.get("page_errors") else "视觉检查未通过"]
    text = str(refused or data.get("error") or data.get("status") or output.split("\n", 1)[0])
    for pattern, label in (
        (r"write inside", "写入超出分配路径"), (r"does not exist|not found", "路径或文件不存在"),
        (r"codec can't encode", "网址字符编码失败"), (r"resolve hostname|nodename", "域名解析失败"),
        (r"timed out|timeout", "等待超时"), (r"at most \d+ sub-agents", "超出允许的小弟数"),
        (r"acceptance check needs", "分工验收字段不合法"), (r"goal is too long", "分工目标过长"),
    ):
        if re.search(pattern, text, re.I):
            return [label]
    return [text[:150] or "没有结构化原因"]


def read_paths(row):
    """Recognize explicit reads, and printed Python data with literal file paths."""
    if row.get("tool") == "read_file":
        path = path_arg(row)
        return (True, {path} if path else set())
    if row.get("tool") != "run_python":
        return False, set()
    code = arguments(row).get("code")
    if not isinstance(code, str) or not re.search(r"\bprint\s*\(", code):
        return False, set()
    if not re.search(r"\bopen\s*\(|\.(?:read_text|read_bytes|read|readlines)\s*\(", code):
        return False, set()
    paths = set()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True, paths
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args or not isinstance(node.args[0], ast.Constant):
            continue
        func = node.func
        if not isinstance(func, (ast.Name, ast.Attribute)):
            continue
        name = func.id if isinstance(func, ast.Name) else func.attr
        value = node.args[0].value
        if name in {"Path", "open"} and isinstance(value, str) and re.search(r"[./]", value) and "\n" not in value:
            mode = node.args[1] if name == "open" and len(node.args) > 1 else None
            if not (isinstance(mode, ast.Constant) and re.search("[wa+x]", str(mode.value))):
                paths.add(value.removeprefix("./"))
    return True, paths


def a_write_or_typed(row, tools):
    raw_calls = row.get("tool_calls")
    names = {t["tool"] for t in tools}
    typed = False
    if isinstance(raw_calls, list):
        for call in raw_calls:
            fn = call.get("function") or {}
            names.add(fn.get("name"))
            args = fn.get("arguments")
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                continue
            typed |= isinstance(args, dict) and any(not isinstance(value, str) for value in args.values())
    if names & WRITES:
        return "写入＋非字符串参数" if typed else "写入（无已观察到的非字符串参数）"
    if typed:
        return "非写入工具＋非字符串参数"
    if names:
        return "其他工具"
    return "没有记录工具"


def quantile(values):
    return statistics.median(values) if values else None


def unique_logs(snapshot, counts):
    """Keep the longest verified copy where a resumed evaluation copied a workbench log."""
    sources = defaultdict(list)
    for path, end in snapshot:
        sources[path.parent.name].append((path, end))
    for paths in sources.values():
        kept = []
        for path, end in sorted(paths, key=lambda item: item[1], reverse=True):
            data = list(read_rows(path, end))
            counts["invalid_lines"] += sum(e["count"] for e in data if e.get("type") == "_invalid_lines")
            rows = [e for e in data if e.get("type") != "_invalid_lines"]
            if kept and any(rows == previous[:len(rows)] for _, previous in kept):
                counts["copied_prefixes_removed"] += 1
                continue
            kept.append((path, rows))
        yield from kept


def main():
    files = sorted(set((ROOT / "workspaces").glob("*/events.jsonl")) |
                   set((ROOT / "eval/results").glob("**/sessions/*/events.jsonl")))
    snapshot = [(path, path.stat().st_size) for path in files]
    periods = service_periods()
    by_tool, by_error, failed_seconds, tool_seconds = Counter(), Counter(), Counter(), Counter()
    tool_examples, fail_examples = defaultdict(Counter), defaultdict(Counter)
    error_examples, elapsed_tools = defaultdict(Counter), defaultdict(list)
    recoveries, recover_time, error_recoveries = defaultdict(list), defaultdict(list), defaultdict(list)
    unresolved = Counter()
    recovery_turns = defaultdict(dict)
    counts, end_counts, event_days = Counter(), Counter(), Counter()
    format_causes, dispatch_causes = Counter(), Counter()
    read_examples, format_examples = defaultdict(Counter), Counter()
    cache_groups, cache_examples = defaultdict(Counter), defaultdict(Counter)
    finish_examples = defaultdict(list)
    long_thought_examples, tiny_examples, brief_examples, max_cache = [], [], [], []
    earliest, latest = float("inf"), 0

    for path, rows in unique_logs(snapshot, counts):
        session = path.parent.name
        counts["distinct_logs"] += 1
        if not rows:
            counts["empty_files"] += 1
            continue
        rows.sort(key=lambda e: e["seq"])
        counts["sessions_with_turns"] += any(r["type"] == "model_turn" for r in rows)
        counts["events"] += len(rows)
        for row in rows:
            event_days[date(row["ts"])] += 1
            earliest, latest = min(earliest, row["ts"]), max(latest, row["ts"])
        annotate(rows)
        sample = reread_waste(rows)
        waste_by_seq = {item["seq"]: item["tokens"] for item in sample["by_turn"]}
        counts["cache_waste_pairs"] += sample["turns"]
        counts["cache_waste_tokens"] += sample["tokens"]
        if sample["turns"]:
            max_cache.append((sample["tokens"], sample["turns"], session))

        model = [row for row in rows if row["type"] == "model_turn"]
        tools = [row for row in rows if row["type"] == "tool_finished"]
        counts["model_turns"] += len(model)
        counts["model_seconds_all"] += sum(map(seconds, model))
        counts["tool_calls"] += len(tools)
        seen_paths, repeat_turns, read_turns = defaultdict(set), set(), set()
        model_index, model_by_run, tools_by_turn = {}, defaultdict(list), defaultdict(list)
        for row in model:
            key = row["_scope"]
            model_by_run[key].append(row)
            model_index[(key, row.get("turn"))] = row
        for row in tools:
            name, key = row["tool"], (row["_scope"], row.get("turn"))
            tools_by_turn[key].append(row)
            tool_seconds[name] += seconds(row)
            elapsed_tools[name].append(seconds(row))
            if seconds(row):
                tool_examples[name][session] += seconds(row)
            if row.get("ok") is False:
                by_tool[name] += 1
                fail_examples[name][session] += 1
                failed_seconds[name] += seconds(row)
                counts["failed_tools"] += 1
                counts["refused_tools"] += bool((row.get("data") or {}).get("refused"))
                for label in failures(row):
                    by_error[(name, label)] += 1
                    error_examples[(name, label)][session] += 1
            elif row.get("ok"):
                is_read, paths = read_paths(row)
                if is_read:
                    counts["successful_read_file" if name == "read_file" else "python_read_print"] += 1
                    if name == "run_python" and re.search(r"\[[^\]\n]{0,70}:[^\]\n]{0,70}\]",
                                                          arguments(row).get("code", "")):
                        counts["python_read_print_with_slice_syntax"] += 1
                    counts["read_calls_without_identifiable_path"] += not paths
                    read_turns.add(key)
                    known = seen_paths[row["_scope"]]
                    if known.intersection(paths):
                        repeat_turns.add(key)
                    known.update(paths)

        next_ok = {}
        for row in reversed(tools):
            tool = row["tool"]
            match = row["_scope"], tool, recovery_target(row)
            if row.get("ok"):
                next_ok[match] = row
            elif row.get("ok") is False:
                recovery = next_ok.get(match)
                if recovery is None:
                    unresolved[tool] += 1
                    continue
                origin, target = row.get("turn"), recovery.get("turn")
                if not isinstance(origin, int) or not isinstance(target, int):
                    unresolved[tool] += 1
                    continue
                recoveries[tool].append(max(0, target - origin))
                recover_time[tool].append(max(0, recovery["ts"] - row["ts"]))
                for label in failures(row):
                    error_recoveries[(tool, label)].append(max(0, target - origin))
                for turn in model_by_run[row["_scope"]]:
                    if origin < (turn.get("turn") or 0) <= target:
                        recovery_turns[tool][(str(path), turn["seq"])] = seconds(turn)

        after = {}
        last_model = {}
        format_turn = set()
        for row in rows:
            kind, scope = row["type"], row["_scope"]
            if kind == "messages_replaced" and row.get("reason") == "compaction":
                counts["compactions"] += 1
                after[scope] = 3
            if kind == "format_error":
                counts["format_error_events"] += 1
                for error in set(row.get("errors") or []):
                    format_causes[re.sub(r"\d+", "#", error)[:140]] += 1
                subject = model_index.get((scope, row.get("turn")))
                if subject and subject["seq"] not in format_turn:
                    counts["format_error_model_turns"] += 1
                    counts["format_error_model_seconds"] += seconds(subject)
                    format_examples[session] += 1
                    format_turn.add(subject["seq"])
            elif kind == "dispatch_refused":
                counts["dispatch_refusals"] += 1
                for reason in set(row.get("reasons") or []):
                    dispatch_causes[re.sub(r"^task (?:'[^']+'|\d+): ", "", reason)[:140]] += 1
            elif kind == "model_turn":
                last_model[scope] = row
                key = scope, row.get("turn")
                cohort = "压缩后同角色前3轮" if after.get(scope, 0) > 0 else "其余轮次"
                if after.get(scope, 0) > 0:
                    after[scope] -= 1
                counts[(cohort, "turns")] += 1
                counts[(cohort, "read")] += key in read_turns
                counts[(cohort, "repeat")] += key in repeat_turns
                if key in repeat_turns:
                    read_examples[cohort][session] += 1
                generated, reasoning = row.get("generated_tokens"), row.get("reasoning_tokens")
                if isinstance(generated, int) and generated > 0 and isinstance(reasoning, int):
                    counts["measured_think_turns"] += 1
                    counts["measured_gen"] += generated
                    counts["measured_think"] += reasoning
                if isinstance(reasoning, int) and reasoning > 4000:
                    counts["long_think"] += 1
                    counts["long_think_wall_s"] += seconds(row)
                    roll = (reasoning, round(seconds(row), 1), session, row["seq"])
                    long_thought_examples.append(roll)
                    logged_tools = tools_by_turn.get(key, [])
                    if (len(logged_tools) == 1 and row.get("content_tokens", 0) <= 80
                            and 0 < len(json.dumps(arguments(logged_tools[0]), ensure_ascii=False)) <= 256
                            and isinstance(logged_tools[0].get("_args"), dict)
                            and logged_tools[0]["tool"] not in WRITES):
                        counts["tiny_after_long"] += 1
                        counts["tiny_after_long_wall_s"] += seconds(row)
                        if isinstance(generated, int) and generated > 0:
                            counts["tiny_thinking_seconds_est"] += max(0, seconds(row) - (row.get("ttft_s") or 0)) * min(1, reasoning / generated)
                            counts["tiny_think_time_covered"] += 1
                        tiny_examples.append((*roll, logged_tools[0]["tool"]))
                    if (not logged_tools and row.get("finish") == "stop"
                            and 0 < row.get("content_tokens", 0) <= 80):
                        counts["short_answer_after_long"] += 1
                        counts["short_answer_after_long_wall_s"] += seconds(row)
                        brief_examples.append(roll)
            elif kind in {"task_finished", "run_finished"}:
                reason = row.get("detail") if kind == "run_finished" else row.get("status")
                if row.get("error") == "deadline_exceeded":
                    reason = "deadline"
                end_counts[(kind, reason or "unknown")] += 1
                if reason in LIMITS:
                    last = last_model.get(scope) if kind == "task_finished" else next(
                        (m for m in reversed(model) if m["seq"] < row["seq"] and m["_scope"][0] == scope[0]
                         and m["_scope"][1] in {"main", "solo", "quick", "ultra"}), None)
                    if last:
                        actions = [t["tool"] for t in tools_by_turn.get((last["_scope"], last.get("turn")), [])]
                        finish_examples[(kind, reason)].append(
                            (session, row["seq"], last.get("finish"), last.get("reasoning_tokens"), actions)
                        )

        cache_turns = [r for r in model if all(k in r for k in ("generated_tokens", "prompt_tokens", "turn"))]
        for a, b in zip(cache_turns, cache_turns[1:]):
            if a.get("role") != b.get("role") or b["turn"] != a["turn"] + 1 or b.get("cached_tokens") is None:
                continue
            if any(x["type"] == "messages_replaced" for x in rows if a["seq"] < x["seq"] < b["seq"]):
                continue
            waste = waste_by_seq.get(b["seq"], 0)
            labels = ("日期", date(b["ts"])), ("档位", profile(a, b, periods)), (
                "前一轮动作", a_write_or_typed(a, tools_by_turn.get((a["_scope"], a["turn"]), []))
            )
            for group in labels:
                stat = cache_groups[group]
                stat["eligible"] += 1
                stat["hits"] += bool(waste)
                stat["tokens"] += waste
                if waste:
                    cache_examples[group][session] += waste

    all_recovery_turns = {key: value for group in recovery_turns.values() for key, value in group.items()}
    counts["all_unique_recovery_turns"] = len(all_recovery_turns)
    counts["all_recovery_model_s"] = sum(all_recovery_turns.values())
    print(json.dumps({
        "files": len(files), "workspaces": sum(p.is_relative_to(ROOT / "workspaces") for p in files),
        "event_range_local": [datetime.fromtimestamp(ts, LOCAL).isoformat(timespec="seconds")
                              for ts in (earliest, latest)] if latest else [],
        "counts": {"/".join(k) if isinstance(k, tuple) else k: round(v, 2) for k, v in counts.items()},
        "dates": event_days, "closed_engine_periods": len(periods),
        "tools": [{"name": n, "attempts": len(elapsed_tools[n]), "failed": by_tool[n],
                   "tool_total_s": round(total, 1), "failed_tool_s": round(failed_seconds[n], 1),
                   "recovered": len(recoveries[n]), "no_observed_recovery": unresolved[n],
                   "median_recovery_turns": quantile(recoveries[n]), "max_recovery_turns": max(recoveries[n], default=None),
                   "median_recovery_elapsed_s": quantile(recover_time[n]),
                   "unique_recovery_turns": len(recovery_turns[n]), "recovery_model_s": round(sum(recovery_turns[n].values()), 1),
                   "examples_tool_s": examples(tool_examples[n]), "failure_examples": examples(fail_examples[n])}
                  for n, total in tool_seconds.most_common()],
        "errors": [{"tool": tool, "error": label, "count": count,
                    "recovered": len(error_recoveries[(tool, label)]),
                    "median_recovery_turns": quantile(error_recoveries[(tool, label)]),
                    "examples": examples(error_examples[(tool, label)])}
                   for (tool, label), count in by_error.most_common()],
        "read_examples": {k: examples(v) for k, v in read_examples.items()},
        "cache": [[*key, dict(stat), examples(cache_examples[key])] for key, stat in sorted(cache_groups.items())],
        "highest_cache_sessions": sorted(max_cache, reverse=True)[:8],
        "long_examples": sorted(long_thought_examples, reverse=True)[:6],
        "tiny_examples": sorted(tiny_examples, reverse=True)[:8],
        "long_then_brief_examples": sorted(brief_examples, reverse=True)[:8],
        "endings": [[*key, count, finish_examples[key]] for key, count in end_counts.most_common()],
        "format_examples": examples(format_examples),
        "format_causes": dict(format_causes.most_common(10)),
        "dispatch_causes": dict(dispatch_causes.most_common(10)),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
