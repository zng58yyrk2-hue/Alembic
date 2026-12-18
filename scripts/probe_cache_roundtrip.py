#!/usr/bin/env python3
"""Compare emitted Qwen4 output with the history template and measure next-turn cache reuse.

The tool calls are recorded, never executed. Run only once the current model run ends:
    python3 scripts/probe_cache_roundtrip.py [--profile turbo]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.deepconf import _events, finished_tool_calls, merge_tool_call_deltas, template_kwargs  # noqa: E402
from src.harness import tools as T  # noqa: E402
from src.harness.agent_loop import SOLO_SYSTEM, SOLO_TOOLS, TODO_TOOL, _history_safe_call  # noqa: E402
from src.server.runtime import RUNTIME_PROFILES, RuntimeSettings, lmstudio_launcher  # noqa: E402

TURN_END = "<|im_end|>"
ASSISTANT_START = "<|im_start|>assistant\n"


@dataclass(frozen=True)
class Scenario:
    name: str
    task: str
    tool: str
    max_tokens: int = 640
    budget: int | None = None
    long_context: bool = False


SCENARIOS = (
    Scenario("small_tool_call", "List the files in the task folder.", "list_files"),
    Scenario("big_write", "In one write_file call, create js/util.js with about 40 lines of "
             "JavaScript for clamp, lerp and a canvas gradient helper.", "write_file", 1900, 192),
    Scenario("update_todo", 'Call update_todo once with items=[{"text":"Inspect input","status":"in_progress"},'
             '{"text":"Review output","status":"pending"}]. Pass items as an array of objects.', "update_todo"),
    Scenario("edit_file", 'Call edit_file once on index.html with the edits array containing one object. '
             'Set old to Hello and new to <span title="greeting">Hello</span>. '
             'Use the edits array of objects.', "edit_file"),
    Scenario("read_file", "Call read_file once on notes.txt with start_line=3 and max_lines=7. "
             "Pass these values as integers.", "read_file"),
    Scenario("write_append", "Call write_file once on notes.txt with content 'Probe note' and append=true. "
             "Pass append as a JSON boolean.", "write_file"),
    Scenario("budget_forced_close", "Think through the architecture, animation and geometry of a procedural "
             "octopus with eight tentacles in depth before acting. Then use write_file to write just one "
             "short sentence to octopus.txt, no outline.", "write_file", 650, 48),
    Scenario("long_context_write", "Write a complete, usable JavaScript utility module of roughly 65 lines for "
             "damped springs and value noise, with no prose, using write_file on utilities.js.",
             "write_file", 2800, 320, True),
)


def post(base, headers, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers={**headers, "Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=180)
    except urllib.error.HTTPError as exc:
        with exc:
            detail = exc.read(1000).decode("utf-8", errors="replace")
        raise OSError(f"{path} HTTP {exc.code}: {detail}") from exc


def template_payload(messages, specs, effort):
    return {"messages": messages, "tools": specs, "chat_template_kwargs": template_kwargs(effort)}


def render(base, headers, messages, specs, effort):
    body = dict(template_payload(messages, specs, effort), add_generation_prompt=True)
    with post(base, headers, "/apply-template", body) as resp:
        prompt = json.load(resp).get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("/apply-template returned no rendered prompt")
    return prompt


def run_turn(base, headers, messages, specs, effort, *, max_tokens, check, budget=None, capture_raw=True,
             reasoning_format=None):
    check()
    body = dict(template_payload(messages, specs, effort),
                temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0,
                repeat_penalty=1.0, seed=7, max_tokens=max_tokens, stream=True,
                stream_options={"include_usage": True}, cache_prompt=True, id_slot=0)
    if capture_raw:
        # This engine refuses logprobs combined with streaming tool calls.
        body.update(stream=False, logprobs=True, top_logprobs=1)
        body.pop("stream_options")
    if budget is not None:
        body["reasoning_budget_tokens"] = budget
    if reasoning_format is not None:
        body["reasoning_format"] = reasoning_format
    raw, reasoning, content, calls, usage = [], [], [], {}, {}
    finish_reason = None
    with post(base, headers, "/v1/chat/completions", body) as resp:
        for event in ([json.load(resp)] if capture_raw else _events(resp, check)):
            check()
            for key, value in (event.get("usage") or {}).items():
                if key == "prompt_tokens_details" and isinstance(value, dict):
                    usage.setdefault(key, {}).update({k: v for k, v in value.items() if v is not None})
                elif value is not None:
                    usage[key] = value
            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            finish_reason = choice.get("finish_reason") or finish_reason
            delta = (choice.get("message") if capture_raw else choice.get("delta")) or {}
            reasoning.append(delta.get("reasoning_content") or "")
            content.append(delta.get("content") or "")
            if delta.get("tool_calls") is not None:
                deltas = [dict(call, index=i) for i, call in enumerate(delta["tool_calls"])] if capture_raw else delta["tool_calls"]
                merge_tool_call_deltas(calls, deltas)
            for item in (choice.get("logprobs") or {}).get("content") or []:
                token_bytes = item.get("bytes")
                if token_bytes:
                    raw.append(bytes(token_bytes))
                elif isinstance(item.get("token"), str):
                    raw.append(item["token"].encode("utf-8"))
    msg = {"role": "assistant", "content": "".join(content), "reasoning_content": "".join(reasoning)}
    if calls:
        msg["tool_calls"] = finished_tool_calls(calls, "probe")
    return msg, raw, usage, finish_reason


def first_diff(a, b):
    end = min(len(a), len(b))
    index = next((i for i in range(end) if a[i] != b[i]), end)
    return index, a[max(0, index - 60):index + 60], b[max(0, index - 60):index + 60]


def exercised(scenario, calls):
    for call in calls:
        if call["function"]["name"] != scenario.tool:
            continue
        try:
            args = json.loads(call["function"]["arguments"])
        except (TypeError, ValueError):
            continue
        if not isinstance(args, dict):
            continue
        if scenario.name == "update_todo":
            items = args.get("items")
            if not (isinstance(items, list) and items and all(isinstance(item, dict) for item in items)):
                continue
        elif scenario.name == "edit_file":
            edits = args.get("edits")
            if not (isinstance(edits, list) and any(
                isinstance(edit, dict) and isinstance(edit.get("old"), str)
                and isinstance(edit.get("new"), str) and '<' in edit["new"] and '"' in edit["new"]
                for edit in edits
            )):
                continue
        elif scenario.name == "read_file":
            if any(type(args.get(key)) is not int or args[key] != value
                   for key, value in (("start_line", 3), ("max_lines", 7))):
                continue
        elif scenario.name == "write_append" and args.get("append") is not True:
            continue
        return True
    return False


def compare_output(entry, prompt_a, prompt_b, raw_pieces):
    if not prompt_b.startswith(prompt_a):
        index, before, after = first_diff(prompt_a, prompt_b)
        entry.update(verdict="prompt prefix differs", first_diff_at=index,
                     prompt_a_around=before, prompt_b_around=after)
        return
    if not raw_pieces:
        entry["verdict"] = "unavailable: no returned logprobs"
        return
    rendered, boundary, _ = prompt_b[len(prompt_a):].partition(TURN_END)
    if not boundary:
        entry["verdict"] = "unavailable: no assistant turn boundary"
        return

    raw_bytes = b"".join(raw_pieces)
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        entry["verdict"] = "unavailable: logged token bytes are not valid UTF-8"
        return
    entry["logged_terminal_marker"] = raw.endswith(TURN_END)
    raw = raw.removesuffix(TURN_END)
    entry["raw_chars"], entry["rendered_chars"] = len(raw), len(rendered)
    entry["raw_has_think_close"] = "</think>" in raw
    entry["rendered_has_think_close"] = "</think>" in rendered
    entry["verdict"] = "identical" if raw == rendered else "output differs"
    if raw != rendered:
        index, before, after = first_diff(raw, rendered)
        entry.update(first_diff_at=index, raw_around=before, rendered_around=after)


def probe(base, headers, specs, effort, scenario, check, *, stream_first=False, reasoning_format=None):
    context = ""
    if scenario.long_context:
        context = "Archived scene measurements, for context only:\n" + "\n".join(
            f"Record {i:04d}: wheel phase {i * 7 % 360} degrees; travel distance {i * 83 % 3971} mm; "
            f"damping sample {i * 187 % 99}/100; source frame (a{i}) passed local review."
            for i in range(380)
        ) + "\n\nNow do the following task. "
    messages = [
        {"role": "system", "content": SOLO_SYSTEM},
        {"role": "user", "content": f"{context}{scenario.task} This is a probe: make only the requested tool call."},
    ]
    prompt_a = render(base, headers, messages, specs, effort)
    msg, raw, usage, finish = run_turn(base, headers, messages, specs, effort, max_tokens=scenario.max_tokens,
                                       budget=scenario.budget, check=check, capture_raw=not stream_first,
                                       reasoning_format=reasoning_format)
    returned_reasoning, returned_content = msg["reasoning_content"], msg["content"]
    if reasoning_format is not None and (returned_content.startswith("<think>") or not returned_reasoning):
        reasoning, close, answer = returned_content.removeprefix("<think>").partition("</think>")
        if close:
            msg = dict(msg, content=answer, reasoning_content=reasoning)
    calls = msg.get("tool_calls", [])
    if calls:
        msg = dict(msg, tool_calls=[_history_safe_call(call) for call in calls])
    follow = [*messages, msg]
    if calls:
        follow.extend({"role": "tool", "tool_call_id": call["id"], "content": "ok"} for call in calls)
    else:
        follow.append({"role": "user", "content": "Reply with OK."})

    check()
    prompt_b = render(base, headers, follow, specs, effort)
    first_prompt, generated = usage.get("prompt_tokens"), usage.get("completion_tokens")
    entry = {"name": scenario.name, "budget": scenario.budget, "finish_reason": finish,
             "expected_tool_arguments_seen": exercised(scenario, calls), "tool_calls": calls,
             "first_prompt_tokens": first_prompt, "gen_tokens": generated, "logprob_pieces": len(raw),
             "prompt_a_has_assistant_start": ASSISTANT_START in prompt_a,
             "prompt_a_is_prefix": prompt_b.startswith(prompt_a)}
    if reasoning_format is not None or stream_first:
        entry.update(reasoning_format=reasoning_format, stream_first=stream_first,
                     returned_reasoning_end=returned_reasoning[-90:], returned_content_end=returned_content[-90:])
    compare_output(entry, prompt_a, prompt_b, raw)
    # Upper-bound reference: the generation count may include an uncached stop token.
    expected = first_prompt + generated if isinstance(first_prompt, int) and isinstance(generated, int) else None
    try:
        _, _, next_usage, _ = run_turn(base, headers, follow, specs, effort, max_tokens=24,
                                       check=check, capture_raw=False)
    except (OSError, ValueError, RuntimeError) as exc:
        next_usage = {}
        entry["error"] = f"next turn: {type(exc).__name__}: {exc}"
    cached = (next_usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    entry.update(next_prompt_tokens=next_usage.get("prompt_tokens"), next_cached_tokens=cached,
                 expected_cached_tokens=expected,
                 next_cached_minus_expected=cached - expected if cached is not None and expected is not None else None,
                 next_cached_minus_last_token_reference=(cached - (expected - 1)
                                                         if cached is not None and expected is not None else None))
    if not stream_first and generated is not None and len(raw) != generated:
        entry["logprob_coverage_note"] = "Logged piece count differs from completion usage (stop/forced tokens may be absent)."
    return entry


def print_verdict(entry):
    label = entry["verdict"]
    if "first_diff_at" in entry:
        label += f' at char {entry["first_diff_at"]}'
    if entry.get("expected_tool_arguments_seen") is False:
        label += " [requested tool/argument shape not observed]"
    print(f'{entry["name"]}: {label}. next_cached={entry.get("next_cached_tokens")} '
          f'vs expected≈{entry.get("expected_cached_tokens")}', flush=True)
    for key in ("prompt_a_around", "prompt_b_around", "raw_around", "rendered_around",
                "logprob_coverage_note", "error"):
        if key in entry:
            print(f"  {key}: {entry[key]!r}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="turbo", choices=sorted(RUNTIME_PROFILES))
    ap.add_argument("--effort", default="xhigh", choices=("low", "high", "xhigh"))
    ap.add_argument("--case", action="append", choices=[scenario.name for scenario in SCENARIOS])
    ap.add_argument("--preserve-reasoning-whitespace", action="store_true",
                    help="test the opt-in Qwen4 template with untrimmed reasoning")
    ap.add_argument("--stream-first", action="store_true", help="measure cache reuse on the production stream path")
    ap.add_argument("--reasoning-format", choices=("none", "deepseek-legacy"),
                    help="probe whether the engine supports a per-request reasoning format")
    a = ap.parse_args()
    settings = RuntimeSettings()
    for key, val in RUNTIME_PROFILES[a.profile].items():
        setattr(settings, key, val)
    settings.profile = a.profile
    settings.preserve_reasoning_whitespace = a.preserve_reasoning_whitespace
    specs = T.tool_specs([n for n in SOLO_TOOLS if n != "update_todo"]) + [TODO_TOOL]
    out_dir = ROOT / "eval" / "results" / f"cache_roundtrip_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True)
    report = {"settings": asdict(settings), "scenarios": []}
    with lmstudio_launcher(settings, out_dir) as started:
        def check():
            if started.abort is not None and started.abort.is_set():
                raise RuntimeError(f"memory watchdog: {started.error()}")

        sample = [{"role": "user", "content": "Test"},
                  {"role": "assistant", "content": "Answer", "reasoning_content": "Test reasoning\n"},
                  {"role": "user", "content": "Next"}]
        rendered = render(started.llm.base_url, started.llm.headers, sample, specs, a.effort)
        report["input_reasoning_whitespace_preserved"] = "Test reasoning\n</think>" in rendered
        for scenario in SCENARIOS:
            if a.case and scenario.name not in a.case:
                continue
            check()
            try:
                entry = probe(started.llm.base_url, started.llm.headers, specs, a.effort, scenario, check,
                              stream_first=a.stream_first, reasoning_format=a.reasoning_format)
            except (OSError, ValueError, RuntimeError) as exc:
                entry = {"name": scenario.name, "verdict": "probe error", "error": f"{type(exc).__name__}: {exc}"}
            report["scenarios"].append(entry)
            (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print_verdict(entry)
    print("report:", out_dir / "report.json")
    return int(any("error" in item for item in report["scenarios"]))


if __name__ == "__main__":
    raise SystemExit(main())
