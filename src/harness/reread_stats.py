"""Estimate prompt re-reading from a session's recorded model turns."""
from __future__ import annotations

from bisect import bisect_right


def reread_waste(events: list[dict]) -> dict:
    """Count unexpectedly uncached tokens between consecutive turns of one role."""
    turns = sorted((event for event in events  # older logs lack some usage fields: skip those turns
                    if event.get("type") == "model_turn" and "generated_tokens" in event
                    and "prompt_tokens" in event and "turn" in event),
                   key=lambda event: event["seq"])
    replacements = sorted(event["seq"] for event in events if event.get("type") == "messages_replaced")
    by_turn = []
    total = 0
    for a, b in zip(turns, turns[1:]):
        if a.get("role") != b.get("role") or b["turn"] != a["turn"] + 1 or b.get("cached_tokens") is None:
            continue
        replacement = bisect_right(replacements, a["seq"])
        if replacement < len(replacements) and replacements[replacement] < b["seq"]:
            continue

        new = b["prompt_tokens"] - a["prompt_tokens"] - a["generated_tokens"]
        uncached = b["prompt_tokens"] - b["cached_tokens"]
        waste = uncached - max(0, new)
        if waste > 200:
            total += waste
            by_turn.append({"seq": b["seq"], "role": b["role"], "turn": b["turn"], "tokens": waste})
    return {"turns": len(by_turn), "tokens": total, "seconds_est": total / 420, "by_turn": by_turn}
