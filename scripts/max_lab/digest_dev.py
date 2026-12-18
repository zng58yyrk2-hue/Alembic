"""Develop the structural digest offline before porting it into the engine."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

_SECTION_HEAD = re.compile(r"^(?:#{1,6}\s*)?(?:section\s+(\d+)|第\s*(\d+)\s*[章节])\b", re.I)
_FIELD_SPLIT = re.compile(r"[｜|;；\t]|,(?=\s*\S)|，")


def field_kind(field):
    field = field.strip()
    if not field:
        return ""
    label = re.match(r"^([^:：=]{1,24}?)\s*[:：=]", field)
    if label:
        return re.sub(r"\d+", "#", label[1].strip()) + ":"
    first = field.split()[0]
    if re.search(r"\d", field):
        return re.sub(r"\d+(?:\.\d+)?", "#", first)[:12]
    return first[:8].lower()


def shape(line):
    return tuple(field_kind(f) for f in _FIELD_SPLIT.split(line))


def digest(prompt, *, min_chars=6000):
    if len(prompt) <= min_chars:
        return None
    section, rows = None, []
    for line in prompt.splitlines():
        text = line.strip()
        if not text:
            continue
        head = _SECTION_HEAD.match(text)
        if head:
            section = head[1] or head[2]
            continue
        rows.append((section, text, shape(text)))
    counts = Counter(s for _, _, s in rows if len(s) >= 2)
    floor = max(8, len(rows) // 25)
    formats = [s for s, c in counts.most_common() if c >= floor]
    records = [r for r in rows if r[2] in formats]
    if len(records) < len(rows) // 2:
        return None
    other = [r for r in rows if r[2] not in formats]
    lines = ["DOCUMENT DIGEST (computed by a program from the task text; every quoted line is verbatim):",
             f"- {len(rows)} non-empty content lines: {len(records)} data records in {len(formats)} repeated "
             f"format(s) and {len(other)} other lines (instructions, rules, amendments).",
             "LINES THAT ARE NOT REPEATED DATA RECORDS, in document order:"]
    lines += [f"  [{'section ' + s if s else 'no section'}] {t}" for s, t, _ in other]
    lines.append("REPEATED RECORD FORMATS (count; first and last example, verbatim):")
    for i, fmt in enumerate(formats, 1):
        group = [r for r in records if r[2] == fmt]
        secs = [s for s, _, _ in group if s]
        span = f", sections {secs[0]}–{secs[-1]}" if secs else ""
        lines.append(f"  {i}. {len(group)} records{span}: {group[0][1]!r}  …  {group[-1][1]!r}")
    return "\n".join(lines), [sum(1 for r in records if r[2] == f) for f in formats]


if __name__ == "__main__":
    data = json.load(open(Path(__file__).resolve().parents[2] / "eval/datasets/dev_v3_main.json"))
    for p in data:
        result = digest(p["prompt"])
        if p["id"] in sys.argv[1:] or (result and not sys.argv[1:]):
            print("=" * 20, p["id"], "chars", len(p["prompt"]))
            print(result[0] if result else None, "\nFORMAT COUNTS:", result[1] if result else None)
    print("short prompts with a digest:", [p["id"] for p in data if len(p["prompt"]) <= 6000 and digest(p["prompt"], min_chars=0)])
