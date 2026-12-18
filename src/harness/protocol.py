"""Turning a model reply into validated tool calls, and malformed ones into one-line feedback.

Design notes (see docs/V7_ULTRA_HARNESS_PROPOSAL.md R10-R13):
- llama-server parses the Qwen4 XML call format into OpenAI ``tool_calls``; that is the primary source.
- Arguments are repaired only in ways that cannot change meaning: code fences around JSON, trailing commas,
  raw control characters inside strings, and integer/number/boolean parameters that arrived as text.
- A call written as text in the visible reply (the server's parser missed it) is recovered from the same XML
  or JSON-in-tags formats. A call that exists only inside the model's thinking is never executed: thinking is
  a draft, so the model is told to emit it for real.
- Large content (files, HTML) should travel as a fenced block in the reply and be referenced by number
  (``block``), which avoids escaping hundreds of lines inside a tool argument.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MAX_ARGUMENT_CHARS = 2 * 1024 * 1024
# 12-09: up to six independent calls per turn (batched reads/searches). No harm seen in logs; not swept.
DEFAULT_MAX_CALLS = 6


@dataclass
class ToolCall:
    name: str
    arguments: Dict[str, Any]
    call_id: str
    repaired: List[str] = field(default_factory=list)  # what was fixed, for the event log
    source: str = "server"  # "server" (parsed by llama-server) or "text" (recovered from the reply)


@dataclass
class ParseResult:
    calls: List[ToolCall]
    errors: List[str]  # one short line each, written for the model to read
    skipped: List[ToolCall] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def feedback(self) -> str:
        return "Your tool call could not be used:\n" + "\n".join(f"- {e}" for e in self.errors) + \
            "\nSend the corrected calls again using exact parameter names. Independent reads can share a turn."


# ----------------------------------------------------------------------------------------- argument repair
_FENCED_JSON = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.S)
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def _strip_trailing_commas(text: str) -> str:
    """Remove commas directly before } or ], but never inside a string literal."""
    out, in_str, escape, i = [], False, False, 0
    while i < len(text):
        ch = text[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            match = _TRAILING_COMMA.match(text, i)
            if match:
                i += 1  # drop the comma, keep the whitespace and bracket
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_arguments(raw: Any) -> Tuple[Optional[Dict[str, Any]], List[str], Optional[str]]:
    """Return (arguments, repairs applied, error)."""
    if isinstance(raw, dict):
        return raw, [], None
    if raw is None or raw == "":
        return {}, [], None
    if not isinstance(raw, str):
        return None, [], "arguments must be a JSON object"
    if len(raw) > MAX_ARGUMENT_CHARS:
        return None, [], f"arguments exceed {MAX_ARGUMENT_CHARS // 1024 // 1024} MiB; put large content in a fenced block"
    repairs: List[str] = []
    text = raw
    fenced = _FENCED_JSON.match(text)
    if fenced:
        text, repairs = fenced.group(1), repairs + ["removed code fence"]
    attempts = [(text, None)]
    stripped = _strip_trailing_commas(text)
    if stripped != text:
        attempts.append((stripped, "removed trailing comma"))
    for candidate, label in attempts:
        for strict in (True, False):
            try:
                value = json.loads(candidate, strict=strict)
            except ValueError:
                continue
            if not isinstance(value, dict):
                return None, repairs, "arguments must be a JSON object, not " + type(value).__name__
            applied = repairs + ([label] if label else []) + ([] if strict else ["allowed raw control characters"])
            return value, applied, None
    return None, repairs, "arguments are not valid JSON (check quotes and escapes, or use a fenced block)"


# ----------------------------------------------------------------------------------------- schema checks
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def _coerce(value: Any, kind: Optional[str]) -> Tuple[Any, Optional[str]]:
    """Coerce text to the declared scalar type when that is unambiguous; returns (value, repair label)."""
    if kind == "integer" and isinstance(value, str) and re.fullmatch(r"-?\d{1,18}", value.strip()):
        return int(value.strip()), "converted text to integer"
    if kind == "number" and isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return value, None
        if number == number and abs(number) != float("inf"):
            return (int(number) if re.fullmatch(r"-?\d+", value.strip()) else number), "converted text to number"
    if kind == "boolean" and isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true", "converted text to boolean"
    return value, None


def validate(name: str, args: Dict[str, Any], schema: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Check arguments against a (flat) JSON schema; returns (arguments, repairs, errors)."""
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    repairs, errors = [], []
    out = dict(args)
    for key in required:
        if key not in out:
            errors.append(f"{name}: missing required parameter '{key}'")
    for key in list(out):
        if key not in props:
            if schema.get("additionalProperties", False) is False:
                errors.append(f"{name}: unknown parameter '{key}' (allowed: {', '.join(sorted(props)) or 'none'})")
            continue
        kind = props[key].get("type")
        value, label = _coerce(out[key], kind)
        if label:
            out[key] = value
            repairs.append(f"{key}: {label}")
        expected = _TYPES.get(kind)
        if expected is not None:
            bad = not isinstance(value, expected) or (kind in ("integer", "number") and isinstance(value, bool))
            if bad:
                errors.append(f"{name}: parameter '{key}' must be {kind}")
                continue
        enum = props[key].get("enum")
        if enum is not None and value not in enum:
            errors.append(f"{name}: parameter '{key}' must be one of {enum}")
    return out, repairs, errors


# ----------------------------------------------------------------------------------------- text recovery
_XML_CALL = re.compile(r"<tool_call>\s*<function=([A-Za-z0-9_.-]+)>(.*?)</function>\s*</tool_call>", re.S)
_XML_PARAM = re.compile(r"<parameter=([A-Za-z0-9_.-]+)>\n?(.*?)\n?</parameter>", re.S)
_JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_ANY_CALL_MARK = re.compile(r"<tool_call>|<function=")


def recover_text_calls(text: str) -> List[Tuple[str, Any]]:
    """Calls written as text: Qwen4 XML (parameters as raw text) or JSON inside <tool_call> tags."""
    found: List[Tuple[int, str, Any]] = []
    for match in _XML_CALL.finditer(text or ""):
        params = {m.group(1): m.group(2) for m in _XML_PARAM.finditer(match.group(2))}
        found.append((match.start(), match.group(1), params))
    for match in _JSON_CALL.finditer(text or ""):
        try:
            obj = json.loads(match.group(1), strict=False)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            found.append((match.start(), obj["name"], obj.get("arguments", obj.get("parameters", {}))))
    return [(name, args) for _, name, args in sorted(found, key=lambda item: item[0])]


def _json_params(args: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
    """XML parameters are text; decode array/object parameters that the schema says are JSON."""
    props = schema.get("properties") or {}
    out = {}
    for key, value in args.items():
        if isinstance(value, str) and (props.get(key) or {}).get("type") in ("array", "object"):
            try:
                value = json.loads(value)
            except ValueError:
                pass
        out[key] = value
    return out


def strip_text_calls(text: str) -> str:
    """The reply without tool calls written as text, once they have been recovered into real calls."""
    return _JSON_CALL.sub("", _XML_CALL.sub("", text or "")).strip()


# ----------------------------------------------------------------------------------------- entry point
def parse_reply(tool_calls: List[Dict[str, Any]], content: str, reasoning: str,
                schemas: Dict[str, Dict[str, Any]], *, max_calls: Optional[int] = None,
                id_prefix: str = "call") -> ParseResult:
    """Validated calls from one model reply. ``schemas`` maps tool name -> JSON-schema ``parameters``."""
    raw: List[Tuple[str, Any, str, str]] = []
    for i, call in enumerate(tool_calls or []):
        fn = call.get("function") or {}
        raw.append((fn.get("name") or "", fn.get("arguments"), call.get("id") or f"{id_prefix}_{i}", "server"))
    if not raw:
        for i, (name, args) in enumerate(recover_text_calls(content)):
            raw.append((name, args, f"{id_prefix}_text_{i}", "text"))
    calls, errors = [], []
    if not raw and _ANY_CALL_MARK.search(reasoning or "") and not _ANY_CALL_MARK.search(content or ""):
        errors.append("the tool call appeared only inside your thinking; emit it as a real tool call")
    if not raw and _ANY_CALL_MARK.search(content or ""):
        errors.append("a tool call in your reply could not be read; use the exact <tool_call> format")
    skipped = []
    if max_calls is not None and len(raw) > max_calls:
        limit = max(0, max_calls)
        skipped = [ToolCall(name, args if isinstance(args, dict) else {}, call_id, source=source)
                   for name, args, call_id, source in raw[limit:]]
        raw = raw[:limit]
    for name, args, call_id, source in raw:
        if name not in schemas:
            errors.append(f"unknown tool '{name}' (available: {', '.join(sorted(schemas))})")
            continue
        parsed, repairs, error = parse_arguments(args)
        if error:
            errors.append(f"{name}: {error}")
            continue
        if source == "text":
            parsed = _json_params(parsed, schemas[name])
            repairs = repairs + ["recovered call written as text"]
        parsed, more, problems = validate(name, parsed, schemas[name])
        if problems:
            errors.extend(problems)
            continue
        calls.append(ToolCall(name=name, arguments=parsed, call_id=call_id, repaired=repairs + more, source=source))
    return ParseResult(calls=calls, errors=errors, skipped=skipped)


# ----------------------------------------------------------------------------------------- fenced blocks
_BLOCK = re.compile(r"^```([^\n`]*)\n(.*?)^```[ \t]*$", re.S | re.M)


def fenced_blocks(text: str) -> List[Tuple[str, str]]:
    """(language, code) for each fenced block in a reply, in order; referenced 1-based by tools."""
    return [(m.group(1).strip().lower(), m.group(2)) for m in _BLOCK.finditer(text or "")]


def resolve_block(text: str, number: Any) -> Tuple[Optional[str], Optional[str]]:
    """Return (code, error) for block ``number`` (1-based) of ``text``."""
    blocks = fenced_blocks(text)
    if isinstance(number, bool) or not isinstance(number, int):
        return None, "block must be an integer"
    if not blocks:
        return None, "your reply contains no fenced code block; write the content in ``` fences first"
    if not 1 <= number <= len(blocks):
        return None, f"block {number} does not exist; your reply has {len(blocks)} fenced block(s)"
    return blocks[number - 1][1], None
