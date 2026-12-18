"""Safe image attachment storage & multimodal message materialization for Vision mode.

Images are validated (MIME + base64 + real file magic bytes + byte limit) and saved under the session
workspace's ``_attachments/`` folder so ``events.jsonl`` stays compact and fast to stream. History messages
store lightweight ``image_ref`` entries that are resolved into inline ``image_url`` data URLs only when
sending to a vision-enabled model, and cleanly degraded to plain text notes when a non-vision profile
(Balanced / Turbo) continues the same conversation.
"""
from __future__ import annotations

import base64
import binascii
import re
import secrets
from typing import Any, Dict, List, Optional

from .workspace import Workspace, WorkspaceError

MAX_IMAGES_PER_MESSAGE = 4
MAX_IMAGE_BYTES = 4 * 1024 * 1024
ATTACHMENTS_DIR = "_attachments"
ALLOWED_IMAGE_MIMES: Dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_DATA_URL_RE = re.compile(r"^data:(image/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=\s]+)$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _detect_image_mime(raw: bytes) -> Optional[str]:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return None


def _clean_display_name(raw_name: Any, ext: str) -> str:
    if isinstance(raw_name, str) and raw_name.strip():
        base = raw_name.strip().replace("\\", "/").rsplit("/", 1)[-1]
        cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
        if cleaned:
            return cleaned[:80]
    return f"image{ext}"


def validate_and_save_images(workspace: Workspace, raw_images: Any) -> List[Dict[str, Any]]:
    """Validate up to 4 inline base64 images (or existing workspace refs), save new ones under ``_attachments/``."""
    if raw_images is None:
        return []
    if not isinstance(raw_images, list):
        raise WorkspaceError("images must be a list")
    if len(raw_images) > MAX_IMAGES_PER_MESSAGE:
        raise WorkspaceError(f"at most {MAX_IMAGES_PER_MESSAGE} images per message")
    saved: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_images, 1):
        if isinstance(item, str):
            data_url, name = item, ""
        elif isinstance(item, dict):
            # Support preserving an already-saved attachment ref (e.g., edit_message).
            if isinstance(item.get("path"), str) and not item.get("data_url"):
                rel = item["path"].strip()
                if not rel.startswith(ATTACHMENTS_DIR + "/"):
                    raise WorkspaceError(f"image #{idx}: invalid attachment path")
                raw = workspace.read_bytes(rel, max_bytes=MAX_IMAGE_BYTES)
                mime = _detect_image_mime(raw)
                if mime not in ALLOWED_IMAGE_MIMES:
                    raise WorkspaceError(f"image #{idx}: stored file is not a supported image")
                saved.append({
                    "path": rel,
                    "name": _clean_display_name(item.get("name"), ALLOWED_IMAGE_MIMES[mime]),
                    "mime": mime,
                    "bytes": len(raw),
                })
                continue
            data_url = item.get("data_url")
            name = item.get("name") or ""
        else:
            raise WorkspaceError(f"image #{idx}: expected an image object or data URL")
        if not isinstance(data_url, str):
            raise WorkspaceError(f"image #{idx}: missing data_url")
        m = _DATA_URL_RE.match(data_url.strip())
        if not m:
            raise WorkspaceError(f"image #{idx}: only PNG, JPEG, WebP or GIF base64 data URLs are allowed")
        declared_mime, b64_body = m.group(1), m.group(2)
        if len(b64_body) > int(MAX_IMAGE_BYTES * 1.45):
            raise WorkspaceError(f"image #{idx}: exceeds {MAX_IMAGE_BYTES // 1024 // 1024} MiB limit")
        try:
            raw = base64.b64decode(b64_body, validate=True)
        except (ValueError, binascii.Error):
            raise WorkspaceError(f"image #{idx}: invalid base64 image data") from None
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise WorkspaceError(f"image #{idx}: image must be between 1 byte and {MAX_IMAGE_BYTES // 1024 // 1024} MiB")
        actual_mime = _detect_image_mime(raw)
        if actual_mime is None or actual_mime not in ALLOWED_IMAGE_MIMES:
            raise WorkspaceError(f"image #{idx}: file header is not a valid PNG, JPEG, WebP or GIF image")
        ext = ALLOWED_IMAGE_MIMES[actual_mime]
        rel = f"{ATTACHMENTS_DIR}/img_{secrets.token_hex(6)}{ext}"
        workspace.write_bytes(rel, raw, max_bytes=MAX_IMAGE_BYTES)
        saved.append({
            "path": rel,
            "name": _clean_display_name(name, ext),
            "mime": actual_mime or declared_mime,
            "bytes": len(raw),
        })
    return saved


def read_attachment_data_url(workspace: Workspace, rel: str) -> str:
    """Read an image strictly from ``_attachments/``, verify magic bytes, and return its inline data URL."""
    if not isinstance(rel, str) or not rel.strip().startswith(ATTACHMENTS_DIR + "/"):
        raise WorkspaceError("attachments must reside under _attachments/")
    raw = workspace.read_bytes(rel.strip(), max_bytes=MAX_IMAGE_BYTES)
    mime = _detect_image_mime(raw)
    if mime not in ALLOWED_IMAGE_MIMES:
        raise WorkspaceError("file is not a supported image")
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def user_content_with_attachments(text: str, attachments: Optional[List[Dict[str, Any]]]) -> Any:
    """Return plain ``text`` when no attachments, else a compact multimodal part list using ``image_ref``."""
    if not attachments:
        return text
    parts: List[Dict[str, Any]] = [{"type": "text", "text": text}]
    for att in attachments:
        parts.append({
            "type": "image_ref",
            "path": att["path"],
            "mime": att.get("mime", "image/png"),
            "name": att.get("name", "image"),
        })
    return parts


def content_as_text(content: Any) -> str:
    """Flatten text or multimodal part list into compact plain text (for compaction/digests/logging)."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    out: List[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            t = part.get("text")
            if isinstance(t, str) and t:
                out.append(t)
        elif ptype == "image_ref":
            label = part.get("name") or part.get("path") or "image"
            path = part.get("path")
            out.append(f"[Attached image: {label} ({path})]" if path else f"[Attached image: {label}]")
        elif ptype == "image_url":
            out.append("[Attached image]")
    return "\n".join(out)


def materialize_messages_for_model(
    messages: List[Dict[str, Any]],
    workspace: Optional[Workspace],
    *,
    vision_enabled: bool,
) -> List[Dict[str, Any]]:
    """Resolve ``image_ref`` parts into ``image_url`` data URLs when ``vision_enabled`` is True;
    otherwise cleanly degrade image parts to text notes so non-vision profiles never fail."""
    out: List[Dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            out.append(msg)
            continue
        new_parts: List[Dict[str, Any]] = []
        has_image = False
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text":
                new_parts.append(part)
            elif ptype == "image_ref":
                path = part.get("path") or ""
                name = part.get("name") or path or "image"
                if vision_enabled and workspace is not None and msg.get("role") == "user":
                    try:
                        url = read_attachment_data_url(workspace, path)
                        new_parts.append({"type": "image_url", "image_url": {"url": url}})
                        has_image = True
                        continue
                    except WorkspaceError:
                        pass
                note = f"[Attached image: {name} (saved at {path})]" if path else f"[Attached image: {name}]"
                if not vision_enabled:
                    note += " (vision is off in the current engine profile)"
                new_parts.append({"type": "text", "text": note})
            elif ptype == "image_url":
                if vision_enabled and msg.get("role") == "user":
                    new_parts.append(part)
                    has_image = True
                else:
                    new_parts.append({"type": "text", "text": "[Attached image (vision is off in the current engine profile)]"})
        if not has_image:
            flat = "\n".join(str(p.get("text") or "") for p in new_parts if p.get("type") == "text").strip()
            out.append({**msg, "content": flat})
        else:
            out.append({**msg, "content": new_parts})
    return out
