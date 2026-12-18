"""What every agent is doing right now (Phase 4-1): the live view behind the workbench's "thinking..." line.

The session event log only gets a ``model_turn`` once a turn is over, and a local 35B turn can take minutes
(reading a long prompt alone can take six). The board keeps, per session and agent, the phase of the call in
flight (reading the prompt / thinking / writing / calling a tool), token counts, speed and the last few hundred
characters of thinking and text, fed by the client's streaming progress callback. It lives in memory only:
nothing here is evidence, and a restart simply starts with an empty board.
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict

TAIL_CHARS = 1600
LIVE_TEXT_CHARS = 24000


class LiveBoard:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def begin(self, session_id: str, agent: str, *, prompt_estimate: int = 0) -> None:
        now = time.time()
        with self._lock:
            agents = self._state.setdefault(session_id, {})
            previous = agents.get(agent) or {}
            agents[agent] = {"phase": "reading", "since": now, "first_token_at": None, "updated": now,
                             "prompt_estimate": int(prompt_estimate), "reasoning_tokens": 0, "content_tokens": 0,
                             "tool_tokens": 0,
                             "reasoning_tail": "", "content_tail": "",
                             "reasoning_text": "", "content_text": "", "tok_s": None,
                             "turns": int(previous.get("turns", 0)) + 1, "active": True}

    def progress(self, session_id: str, agent: str, update: Dict[str, Any]) -> None:
        now = time.time()
        with self._lock:
            entry = self._state.get(session_id, {}).get(agent)
            if entry is None:
                return
            entry["updated"] = now
            entry["reasoning_tokens"] = int(update.get("reasoning_tokens") or entry["reasoning_tokens"])
            entry["content_tokens"] = int(update.get("content_tokens") or entry["content_tokens"])
            # A file written through a tool call streams as call arguments: count it, or the speed seems to drop.
            entry["tool_tokens"] = int(update.get("tool_tokens") or entry.get("tool_tokens", 0))
            r_delta, c_delta = update.get("reasoning_delta"), update.get("content_delta")
            phase = update.get("phase")
            if r_delta:
                entry["reasoning_tail"] = (entry["reasoning_tail"] + r_delta)[-TAIL_CHARS:]
                entry["reasoning_text"] = (entry["reasoning_text"] + r_delta)[-LIVE_TEXT_CHARS:]
                entry["phase"] = "thinking"
            if c_delta:
                entry["content_tail"] = (entry["content_tail"] + c_delta)[-TAIL_CHARS:]
                entry["content_text"] = (entry["content_text"] + c_delta)[-LIVE_TEXT_CHARS:]
                entry["phase"] = "writing"
            if phase == "tool_call":
                entry["phase"] = "calling"
            if (r_delta or c_delta or phase == "tool_call") and entry["first_token_at"] is None:
                entry["first_token_at"] = now
            start = entry["first_token_at"]
            produced = entry["reasoning_tokens"] + entry["content_tokens"] + entry["tool_tokens"]
            if start is not None and now - start >= 1.0 and produced:
                entry["tok_s"] = round(produced / (now - start), 1)

    def end(self, session_id: str, agent: str) -> None:
        with self._lock:
            entry = self._state.get(session_id, {}).get(agent)
            if entry is not None:
                entry["active"] = False
                entry["phase"] = "idle"
                entry["updated"] = time.time()

    def snapshot(self, session_id: str) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            agents = {name: dict(entry, elapsed_s=round(now - entry["since"], 1))
                      for name, entry in self._state.get(session_id, {}).items()}
        return {"agents": agents, "time": now}

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._state.pop(session_id, None)


class LiveClient:
    """Wraps the client an agent uses: reports its calls to the board, otherwise changes nothing."""

    def __init__(self, inner, board: LiveBoard, session_id: str, agent: str) -> None:
        self.inner, self.board, self.session_id, self.agent = inner, board, session_id, agent

    def generate_trajectory(self, messages, **kwargs):
        from .scheduler import estimate_prompt_tokens
        try:
            estimate = estimate_prompt_tokens(messages, kwargs.get("tools"))
        except Exception:
            estimate = 0
        self.board.begin(self.session_id, self.agent, prompt_estimate=estimate)
        downstream = kwargs.get("progress_cb")

        def progress(update: Dict[str, Any]) -> None:
            self.board.progress(self.session_id, self.agent, update)
            if downstream is not None:
                downstream(update)

        kwargs["progress_cb"] = progress
        try:
            return self.inner.generate_trajectory(messages, **kwargs)
        finally:
            self.board.end(self.session_id, self.agent)

    def __getattr__(self, name: str) -> Any:  # client, vision_enabled, ... of the wrapped client
        return getattr(self.inner, name)

