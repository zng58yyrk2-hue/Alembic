"""Sessions are first-class (product decision 2026-12-08): every conversation is a folder

    workspaces/<session_id>/
        session.json   name card: title, created/updated, mode, status
        events.jsonl   the complete event log: append-only, numbered 1, 2, 3, ... with no gaps
        files/         the task folder the tools work in

Switching sessions in any client is just reading another log; a client that lost its connection resumes
from the last sequence number it saw. The log records every message verbatim (``message`` events), so a
conversation can be rebuilt exactly - for replay, and to continue a stopped task step by step.

Concurrency: many sessions may be written at the same time (one lock each). Exactly one process may write a
given session (an exclusive lock file held while it is open for writing); any process may read. A crash in
the middle of an append leaves at most a partial last line, which is cut off on the next open for writing.
Deleting moves the folder to ``workspaces/.trash/`` so it can be restored.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .workspace import DEFAULT_BASE, Workspace, new_task_id

SCHEMA = 1
MODES = ("quick", "solo", "ultra")
STATUSES = ("idle", "running", "paused", "stopped", "done", "failed", "incomplete")
_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")
RESERVED_FIELDS = frozenset({"seq", "ts", "session", "agent", "type"})


class SessionError(ValueError):
    pass


def _atomic_json(path: Path, data: Dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_events(path: Path, since: int = 0) -> List[Dict[str, Any]]:
    """Complete events with seq > since. A partial last line (crash mid-append) is ignored."""
    out = []
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return out
    end = data.rfind(b"\n")
    for line in data[:end + 1].splitlines():
        if line.strip():
            event = json.loads(line)
            if event["seq"] > since:
                out.append(event)
    return out


class EventCursor:
    """Incremental reader for a single stream. Only complete lines advance the byte offset."""

    def __init__(self, path: Path, since: int = 0, generation: Optional[str] = None) -> None:
        self.path, self.since, self.generation = path, since, generation
        self.offset = 0
        self._started = False

    def read(self) -> Optional[List[Dict[str, Any]]]:
        """New events, or None when the caller must reset its view of the history."""
        try:
            log = self.path.open("rb")
        except FileNotFoundError:
            return None if self.generation is not None or self.since else []
        with log:
            info = os.fstat(log.fileno())
            generation = f"{info.st_dev}-{info.st_ino}"
            if ((self.generation is not None and generation != self.generation)
                    or info.st_size < self.offset):
                return None
            self.generation = generation
            if self._started and info.st_size == self.offset:
                return []
            log.seek(self.offset)
            events = []
            last_seq = 0
            while True:
                line = log.readline()
                if not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                if line.strip():
                    event = json.loads(line)
                    last_seq = event["seq"]
                    if last_seq > self.since:
                        events.append(event)
            if not self._started and self.since > last_seq:
                return None
            self._started = True
            if events:
                self.since = events[-1]["seq"]
            return events


class AgentSink:
    """What one agent (main, sub1, solo, host ...) writes through; every event names the agent."""

    def __init__(self, session: "Session", agent: str) -> None:
        self.session, self.agent = session, agent

    def emit(self, event_type: str, /, **data: Any) -> Dict[str, Any]:
        return self.session.append(event_type, agent=self.agent, **data)


class Session:
    def __init__(self, folder: Path, *, writable: bool) -> None:
        self.folder = folder
        self.id = folder.name
        self.meta_path = folder / "session.json"
        self.events_path = folder / "events.jsonl"
        self.writable = writable
        self._lock = threading.Lock()
        self._writer_fh = None
        self._subscribers: List[Callable[[Dict[str, Any]], None]] = []
        self._seq: Optional[int] = None
        if writable:
            fh = open(folder / ".writer.lock", "a+")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                raise SessionError(f"session {self.id} is already open for writing in another process") from None
            self._writer_fh = fh
            self._repair_tail()
            self._seq = self.seq

    @property
    def seq(self) -> int:
        if self._seq is None:
            events = read_events(self.events_path)
            self._seq = events[-1]["seq"] if events else 0
        return self._seq

    # ------------------------------------------------------------------ name card
    @property
    def meta(self) -> Dict[str, Any]:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def update_meta(self, **changes: Any) -> Dict[str, Any]:
        self._require_writer()
        if "status" in changes and changes["status"] not in STATUSES:
            raise SessionError(f"unknown status {changes['status']!r}")
        if "mode" in changes and changes["mode"] not in MODES:
            raise SessionError(f"unknown mode {changes['mode']!r}")
        if "title" in changes:
            changes["title"] = _clean_title(changes["title"])
        with self._lock:
            meta = self.meta
            meta.update(changes, updated=time.time())  # full precision: list order must not tie
            _atomic_json(self.meta_path, meta)
        if changes:
            self.append("session_updated", agent="host", changes=changes)
        return meta

    @property
    def workspace(self) -> Workspace:
        return Workspace(self.folder / "files")

    # ------------------------------------------------------------------ event log
    def _require_writer(self) -> None:
        if not self.writable or self._writer_fh is None:
            raise SessionError(f"session {self.id} is open read-only")

    def _repair_tail(self) -> None:
        try:
            size = self.events_path.stat().st_size
        except FileNotFoundError:
            return
        if size == 0:
            return
        with open(self.events_path, "rb+") as fh:
            data = fh.read()
            if not data.endswith(b"\n"):
                fh.truncate(data.rfind(b"\n") + 1)

    def append(self, event_type: str, /, *, agent: str, **data: Any) -> Dict[str, Any]:
        self._require_writer()
        clash = RESERVED_FIELDS.intersection(data)
        if clash:
            raise SessionError(f"event fields {sorted(clash)} are reserved")
        with self._lock:
            self._seq = self.seq + 1
            event = {"seq": self._seq, "ts": round(time.time(), 3), "session": self.id, "agent": agent,
                     "type": event_type, **data}
            line = (json.dumps(event, ensure_ascii=False, default=str) + "\n").encode("utf-8")
            fd = os.open(self.events_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        for callback in list(self._subscribers):
            try:
                callback(event)
            except Exception:  # a broken viewer never stops the work
                pass
        return event

    def events(self, since: int = 0) -> List[Dict[str, Any]]:
        return read_events(self.events_path, since)

    def rewind_before(self, seq: int) -> Dict[str, Any]:
        """Truncate the event log to right before the ``user_message`` event at ``seq``.
        Returns the removed ``user_message`` event so the caller can inspect its text/metadata."""
        self._require_writer()
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
            raise SessionError("seq must be a positive integer")
        with self._lock:
            all_events = read_events(self.events_path)
            target = next((e for e in all_events if e.get("seq") == seq), None)
            if target is None or target.get("type") != "user_message":
                raise SessionError("message not found")
            kept = [e for e in all_events if e["seq"] < seq]
            payload = "".join(json.dumps(e, ensure_ascii=False, default=str) + "\n" for e in kept).encode("utf-8")
            tmp = self.events_path.with_name(f".{self.events_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.write(fd, payload)
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, self.events_path)
            self._seq = kept[-1]["seq"] if kept else 0
            return target

    def subscribe(self, callback: Callable[[Dict[str, Any]], None]) -> Callable[[], None]:
        self._subscribers.append(callback)
        return lambda: self._subscribers.remove(callback) if callback in self._subscribers else None

    def sink(self, agent: str) -> AgentSink:
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", agent):
            raise SessionError("invalid agent name")
        return AgentSink(self, agent)

    def rebuild_messages(self, agent: str) -> List[Dict[str, Any]]:
        """The exact message list an agent had, from its ``message`` events (for replay and continuing)."""
        messages: List[Dict[str, Any]] = []
        for e in self.events():
            if e["agent"] != agent:
                continue
            if e["type"] == "message":
                messages.append(e["message"])
            elif e["type"] == "messages_replaced":
                messages = list(e["messages"])
        return messages

    def context_usage(self) -> List[Dict[str, Any]]:
        """Per model call: who, prompt tokens, how many came from cache (for the status bar)."""
        return [{"seq": e["seq"], "agent": e["agent"], "prompt_tokens": e.get("prompt_tokens"),
                 "cached_tokens": e.get("cached_tokens")} for e in self.events() if e["type"] == "model_turn"]

    def close(self) -> None:
        fh, self._writer_fh = self._writer_fh, None
        if fh is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _clean_title(title: Any) -> str:
    if not isinstance(title, str):
        raise SessionError("title must be text")
    title = " ".join(title.split())[:80]
    return title or "Untitled"


class SessionStore:
    def __init__(self, base: Path = DEFAULT_BASE) -> None:
        self.base = base
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.trash = base / ".trash"

    def _folder(self, session_id: str) -> Path:
        if not isinstance(session_id, str) or not _ID.match(session_id):
            raise SessionError("invalid session id")
        return self.base / session_id

    def create(self, title: str = "", mode: str = "ultra", *, session_id: Optional[str] = None) -> Session:
        if mode not in MODES:
            raise SessionError(f"unknown mode {mode!r}")
        folder = self._folder(session_id or new_task_id())
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            raise SessionError(f"session {folder.name} already exists") from None
        (folder / "files").mkdir(mode=0o700)
        now = time.time()
        _atomic_json(folder / "session.json", {"schema": SCHEMA, "id": folder.name, "title": _clean_title(title or "New session"),
                                               "mode": mode, "status": "idle", "created": now, "updated": now})
        session = Session(folder, writable=True)
        session.append("session_created", agent="host", title=session.meta["title"], mode=mode)
        return session

    def open(self, session_id: str, *, writable: bool = False) -> Session:
        folder = self._folder(session_id)
        if not (folder / "session.json").is_file():
            raise SessionError(f"no session {session_id}")
        return Session(folder, writable=writable)

    def list(self) -> List[Dict[str, Any]]:
        rows = []
        for folder in self.base.iterdir():
            if folder.name.startswith(".") or not (folder / "session.json").is_file():
                continue
            try:
                rows.append(json.loads((folder / "session.json").read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return sorted(rows, key=lambda m: (m.get("updated", 0), m.get("created", 0), m.get("id", "")), reverse=True)

    def delete(self, session_id: str) -> str:
        """Move to the trash; refuses while the session is open for writing or marked running."""
        folder = self._folder(session_id)
        if not folder.is_dir():
            raise SessionError(f"no session {session_id}")
        probe = open(folder / ".writer.lock", "a+")
        try:
            fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            probe.close()
            raise SessionError("stop the session before deleting it") from None
        try:
            meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
            if meta.get("status") == "running":
                raise SessionError("stop the session before deleting it")
            self.trash.mkdir(mode=0o700, exist_ok=True)
            target = self.trash / f"{session_id}--{int(time.time())}"
            shutil.move(str(folder), str(target))
        finally:
            fcntl.flock(probe.fileno(), fcntl.LOCK_UN)
            probe.close()
        return target.name

    def trashed(self) -> List[str]:
        return sorted(p.name for p in self.trash.iterdir()) if self.trash.is_dir() else []

    def restore(self, trash_name: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9-]{1,64}--\d+", trash_name or ""):
            raise SessionError("invalid trash entry")
        source = self.trash / trash_name
        session_id = trash_name.rsplit("--", 1)[0]
        target = self._folder(session_id)
        if not source.is_dir():
            raise SessionError(f"no trash entry {trash_name}")
        if target.exists():
            raise SessionError(f"a session {session_id} already exists")
        shutil.move(str(source), str(target))
        return session_id
