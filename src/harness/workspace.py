"""A task's private folder: the only place harness tools may read or write.

Every path is relative, normalized, and walked component by component with lstat so that '..', absolute
paths and symbolic links (including ones created later by sandboxed code) can never lead outside. Files are
opened with O_NOFOLLOW. Size, file-count and total-byte limits keep a runaway loop from filling the disk.
"""
from __future__ import annotations

import os
import re
import secrets
import stat
import time
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Tuple

from .web_vendor import is_vendor_copy as _is_vendor_copy

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / "workspaces"
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_FILES = 500
# "~" is outside the workspace path alphabet. Staged writes must never appear in another worker's listing.
_STAGING_PREFIX = ".write~"
_NAME = re.compile(r"^[A-Za-z0-9._@+-][A-Za-z0-9._@+ -]{0,127}$")


class WorkspaceError(ValueError):
    """A request the model made that the workspace refuses; the message is shown to the model."""


def new_task_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


class Workspace:
    def __init__(self, root: Path) -> None:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.root = Path(os.path.realpath(root))
        if not stat.S_ISDIR(os.lstat(self.root).st_mode):
            raise WorkspaceError("workspace root is not a directory")

    @classmethod
    def create(cls, task_id: Optional[str] = None, base: Path = DEFAULT_BASE) -> "Workspace":
        task_id = task_id or new_task_id()
        if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", task_id):
            raise WorkspaceError("invalid task id")
        return cls(base / task_id)

    # ------------------------------------------------------------------ path safety
    def _parts(self, rel: str) -> Tuple[str, ...]:
        if not isinstance(rel, str) or not rel.strip():
            raise WorkspaceError("path must be a non-empty relative path")
        if "\x00" in rel or "\\" in rel:
            raise WorkspaceError("path contains a forbidden character")
        pure = PurePosixPath(rel.strip())
        if pure.is_absolute():
            raise WorkspaceError("path must be relative to the task folder")
        parts = tuple(p for p in pure.parts if p not in ("", "."))
        if not parts:
            return ()
        for part in parts:
            if part == ".." or not _NAME.match(part):
                raise WorkspaceError(f"invalid path component {part!r}")
        if len(parts) > 12:
            raise WorkspaceError("path is nested too deeply")
        return parts

    def resolve(self, rel: str, *, must_exist: bool = False, for_write: bool = False) -> Path:
        parts = self._parts(rel) if rel not in (".", "") else ()
        current = self.root
        for i, part in enumerate(parts):
            current = current / part
            try:
                mode = os.lstat(current).st_mode
            except FileNotFoundError:
                if must_exist:
                    raise WorkspaceError(f"{rel} does not exist") from None
                if for_write:
                    return self.root.joinpath(*parts)
                raise WorkspaceError(f"{rel} does not exist") from None
            if stat.S_ISLNK(mode):
                raise WorkspaceError(f"{rel} goes through a symbolic link, which is not allowed")
            if i < len(parts) - 1 and not stat.S_ISDIR(mode):
                raise WorkspaceError(f"{'/'.join(parts[:i + 1])} is not a folder")
        return current

    # ------------------------------------------------------------------ accounting
    def files(self) -> List[Tuple[str, int]]:
        out = []
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if not os.path.islink(os.path.join(dirpath, d)))
            for name in sorted(filenames):
                if name.startswith(_STAGING_PREFIX):
                    continue
                full = os.path.join(dirpath, name)
                info = os.lstat(full)
                if stat.S_ISREG(info.st_mode):
                    out.append((os.path.relpath(full, self.root), info.st_size))
        return out

    def snapshot(self, max_bytes: int = 16 * 1024 * 1024) -> Dict[str, str]:
        """All text files, for copying into a sandbox run."""
        out, total = {}, 0
        for rel, size in self.files():
            if rel.startswith("_attachments/") or _is_vendor_copy(rel):
                continue
            total += size
            if total > max_bytes:
                raise WorkspaceError("workspace is too large to copy into the sandbox")
            try:
                out[rel] = self.read_text(rel)
            except (WorkspaceError, UnicodeDecodeError):
                continue
        return out

    # ------------------------------------------------------------------ file operations
    def read_bytes(self, rel: str, *, max_bytes: int = 4 * 1024 * 1024) -> bytes:
        limit = min(max_bytes, 4 * 1024 * 1024)
        path = self.resolve(rel, must_exist=True)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as fh:
            info = os.fstat(fh.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise WorkspaceError(f"{rel} is not a regular file")
            if info.st_size > limit:
                raise WorkspaceError(f"{rel} exceeds the {limit}-byte read limit")
            data = fh.read(limit + 1)
            if len(data) > limit:
                raise WorkspaceError(f"{rel} exceeds the {limit}-byte read limit")
        return data

    def read_text(self, rel: str, *, max_bytes: int = MAX_FILE_BYTES) -> str:
        data = self.read_bytes(rel, max_bytes=min(max_bytes, MAX_FILE_BYTES))
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            raise WorkspaceError(f"{rel} is not UTF-8 text") from None

    def write_bytes(self, rel: str, data: bytes, *, max_bytes: int = 4 * 1024 * 1024) -> int:
        if not isinstance(data, (bytes, bytearray)):
            raise WorkspaceError("content must be bytes")
        raw = bytes(data)
        limit = min(max_bytes, 4 * 1024 * 1024)
        if len(raw) > limit:
            raise WorkspaceError(f"file would exceed {limit // 1024 // 1024} MiB")
        path = self.resolve(rel, for_write=True)
        existing = {r: s for r, s in self.files()}
        relnorm = os.path.relpath(path, self.root)
        if relnorm not in existing and len(existing) >= MAX_FILES:
            raise WorkspaceError(f"the task folder already has {MAX_FILES} files")
        if sum(existing.values()) - existing.get(relnorm, 0) + len(raw) > MAX_TOTAL_BYTES:
            raise WorkspaceError("the task folder would exceed its size limit")
        parent = self.root
        for part in Path(relnorm).parts[:-1]:
            parent = parent / part
            try:
                os.mkdir(parent, 0o700)
            except FileExistsError:
                if stat.S_ISLNK(os.lstat(parent).st_mode) or not parent.is_dir():
                    raise WorkspaceError(f"{part} is not a folder") from None
        if path.exists() or os.path.islink(path):
            if not stat.S_ISREG(os.lstat(path).st_mode):
                raise WorkspaceError(f"{rel} exists and is not a regular file")
        tmp = path.with_name(f"{_STAGING_PREFIX}{secrets.token_hex(12)}")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return len(raw)

    def write_text(self, rel: str, text: str) -> int:
        if not isinstance(text, str):
            raise WorkspaceError("content must be text")
        return self.write_bytes(rel, text.encode("utf-8"), max_bytes=MAX_FILE_BYTES)

    def edit(self, rel: str, old: str, new: str) -> int:
        """Replace one exact, unique occurrence; returns the line number where it starts."""
        text = self.read_text(rel)
        if not old:
            raise WorkspaceError("old text must not be empty")
        count = text.count(old)
        if count != 1:
            raise WorkspaceError(f"old text occurs {count} times in {rel}; it must occur exactly once")
        index = text.index(old)
        self.write_text(rel, text[:index] + new + text[index + len(old):])
        return text[:index].count("\n") + 1

    def edit_many(self, rel: str, edits: List[Tuple[str, str]]) -> List[int]:
        """Atomically apply a batch of exact unique replacements in order; writes once or leaves file untouched."""
        if not edits:
            raise WorkspaceError("edits must be a non-empty list")
        if len(edits) > 20:
            raise WorkspaceError("at most 20 edits per edit_file call")
        text = self.read_text(rel)
        lines: List[int] = []
        for idx, (old, new) in enumerate(edits, 1):
            if not isinstance(old, str) or not isinstance(new, str):
                raise WorkspaceError(f"edit #{idx}: 'old' and 'new' must be strings")
            if not old:
                raise WorkspaceError(f"edit #{idx}: old text must not be empty")
            count = text.count(old)
            if count != 1:
                raise WorkspaceError(
                    f"edit #{idx}: old text occurs {count} times in {rel}; it must occur exactly once"
                )
            index = text.index(old)
            lines.append(text[:index].count("\n") + 1)
            text = text[:index] + new + text[index + len(old):]
        self.write_text(rel, text)
        return lines

    def listing(self, rel: str = ".") -> List[Tuple[str, int]]:
        base = self.resolve(rel, must_exist=True) if rel not in (".", "") else self.root
        prefix = os.path.relpath(base, self.root)
        return [(r, s) for r, s in self.files() if prefix == "." or r == prefix or r.startswith(prefix + os.sep)]
