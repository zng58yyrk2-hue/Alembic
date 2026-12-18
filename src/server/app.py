"""Local workbench HTTP server. Phase 2-7 shipped it read-only; Phase 4-1 adds actions through HarnessCore.

Security from the first version (proposal R18/R19), because a local page that can run code is a target for
any website the user visits:
  * binds 127.0.0.1 only;
  * a random token per launch; every /api request needs ``Authorization: Bearer <token>`` (compared in
    constant time). The token reaches the page in the URL fragment, which browsers never send to servers;
  * the Host header must be this exact loopback address and port (defeats DNS rebinding), and an Origin
    header, when present, must be the same origin (defeats cross-site requests); no CORS headers are sent;
  * actions are POST with a JSON body only (Content-Type checked, size capped), on top of the token;
  * static pages carry a strict CSP (scripts only from this server, no framing) and no-store caching;
  * session ids and file paths go through the same validation as the harness (no traversal), file reads are
    capped and text-only, and the page renders model output with textContent only;
  * pages the model wrote are previewed only through short-lived capability URLs served with a CSP ``sandbox``
    (an opaque origin: no access to this page, its token or the API) and no network at all.
The live stream follows appends to the session's event log, so it also shows sessions run by another process (CLI).
Without a core the server stays the read-only viewer: every action answers 405.
"""
from __future__ import annotations

import hmac
import json
import mimetypes
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

from ..harness.attachments import read_attachment_data_url
from ..harness.btw import SideQuestionBusy
from ..harness.sessions import EventCursor, MODES, SessionError, SessionStore
from ..harness.visual import review_sheet
from ..harness.web_acceptance import consensus, requirements, visual_items
from ..harness.web_search import web_search_status
from ..harness import web_vendor
from ..harness.workspace import WorkspaceError
from .auto_profile import choose_profile

WEB_ROOT = Path(__file__).resolve().parents[2] / "web"
STATIC = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/md.js": "md.js",
          "/app.css": "app.css", "/favicon.svg": "favicon.svg"}
PAGE_CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
            "frame-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
# Model-written pages: an opaque sandboxed origin with inline code allowed and every network path closed.
PREVIEW_CSP = ("sandbox allow-scripts allow-pointer-lock; default-src 'none'; "
               "script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; "
               "font-src data:; media-src data: blob:; worker-src blob:; base-uri 'none'; form-action 'none'")
# frame-ancestors names this server's own origins (filled in per port): 'self' is ambiguous for a sandboxed,
# opaque-origin document, and the preview may only ever be framed by the workbench page itself.
PREVIEW_TYPES = {".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8",
                 ".svg": "image/svg+xml"}
PREVIEW_TTL_S = 30 * 60
MAX_FILE_VIEW = 256 * 1024
MAX_PREVIEW = 8 * 1024 * 1024
MAX_BODY = 2 * 1024 * 1024
MAX_MESSAGE_BODY = 10 * 1024 * 1024
MAX_MESSAGE_CHARS = 350_000
_SESSION_PATH = re.compile(r"^/api/sessions/([A-Za-z0-9-]{1,64})(/[a-z]+)?$")
_SIDE_PATH = re.compile(r"^/api/sessions/([A-Za-z0-9-]{1,64})/btw/([0-9a-f]{32})(/cancel)?$")
_PREVIEW_PATH = re.compile(r"^/preview/([A-Za-z0-9_-]{20,64})$")


class Workbench:
    def __init__(self, store: SessionStore, *, port: int = 0, token: Optional[str] = None,
                 memory_probe=None, host: str = "127.0.0.1", core=None, runtime=None) -> None:
        if host != "127.0.0.1":
            raise ValueError("the workbench only listens on 127.0.0.1")
        self.store = store
        self.core = core
        self.runtime = runtime
        if runtime is not None and core is not None:
            runtime.on_stop_runs = self.stop_all_runs
            runtime.is_busy = lambda except_session=None: core.btw.busy or any(
                sid != except_session for sid in self.live_sessions())
            core.web_review = self.review_web_page
            runtime.on_profile_change = lambda s: core.reconfigure_limits(
                n_slots=s.parallel, ctx_size=s.ctx_size, compact_at_tokens=s.compact_at_tokens
            )
        self.token = token or secrets.token_urlsafe(32)
        self.memory_probe = memory_probe
        self._memory_cache: Optional[Tuple[float, Any]] = None  # monotonic() starts near 0 at process start
        self._previews: Dict[str, Tuple[str, str, float]] = {}
        self._preview_lock = threading.Lock()
        self.httpd = ThreadingHTTPServer((host, port), _handler(self))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.allowed_hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self.allowed_origins = {f"http://{h}" for h in self.allowed_hosts}
        self._thread: Optional[threading.Thread] = None
        self.stopping = threading.Event()
        self.send_lock = threading.Lock()

    def review_web_page(self, session, request, sheet, cancel, deadline):
        """Borrow Vision for one isolated review. Never hold up sends during loading or inference."""
        runtime = self.runtime
        with self.send_lock:
            if cancel.is_set() or self.stopping.is_set() or runtime.state != "ready":
                return {"ok": False, "reason": "not_ready"}
            if time.monotonic() >= deadline:
                return {"ok": False, "reason": "timeout"}
            original = runtime.settings.profile
            switched = not runtime.settings.vision
            if switched:
                if original == "vision" or runtime.is_busy(except_session=session.id):
                    return {"ok": False, "reason": "vision_unavailable"}
                try:
                    runtime.set_profile("vision", review_session=session.id)
                except Exception:
                    return {"ok": False, "reason": "switch_failed"}

        try:
            client = runtime.wait_client(cancel, timeout=min(30, deadline - time.monotonic()))
            if client is None or not getattr(client, "vision_enabled", False) or cancel.is_set():
                verdict = {"ok": False, "reason": "vision_unavailable"}
            else:
                llm = self.core.llm_for(session, "visual_review", "sub")
                eligible = visual_items(requirements(request))
                votes = []
                # Same pixels, three independent samples. A single Vision lease covers the whole review.
                for seed in (7, 17, 27):
                    if cancel.is_set() or time.monotonic() >= deadline:
                        break
                    vote = review_sheet(llm, request, sheet, seed=seed, cancel=cancel,
                                        deadline=deadline, strict=True, items=eligible)
                    votes.append(vote)
                    if not vote.get("ok"):
                        break
                verdict = consensus(votes, eligible)
        except Exception:
            verdict = {"ok": False, "reason": "review_failed"}

        if switched:
            try:
                # Another chat may have started during review. The same busy guard must still apply.
                with self.send_lock:
                    runtime.set_profile(original, review_session=session.id)
                # A long Solo history may not fit in Vision. Check the original engine before asking for edits.
                if verdict["ok"] and (verdict["missing"] or verdict["defects"]) and (
                        runtime.wait_client(cancel, timeout=min(30, deadline - time.monotonic())) is None):
                    return {"ok": False, "reason": "restore_failed"}
            except Exception:
                return {"ok": False, "reason": "restore_failed"}
        return verdict

    def auto_switch_profile(self, sid: str, *, effort: Optional[str], has_images: bool,
                            edit_seq: Optional[int] = None) -> Optional[Dict[str, str]]:
        """Move the engine to the profile this message needs. Returns {from, to, reason} when it switched.

        A switch the message cannot do without (images, Ultra/Max) raises RuntimeError when another run blocks it;
        an optional one (Turbo for solo work) is simply skipped then."""
        runtime, core = self.runtime, self.core
        session = self.store.open(sid)
        if edit_seq is not None and not has_images:
            # An edit without new images keeps the original message's attachments (core.edit_message).
            has_images = any(e.get("seq") == edit_seq and e.get("type") == "user_message" and e.get("attachments")
                             for e in session.events())
        usage = session.context_usage()
        current = runtime.settings.profile
        choice = choose_profile(
            current, mode=session.meta.get("mode"), effort=effort, has_images=has_images,
            session_has_images=any(rel.startswith("_attachments/") for rel, _ in session.workspace.files()),
            prompt_tokens=usage[-1]["prompt_tokens"] if usage else 0)
        if choice.target == current:
            return None
        busy = bool(self.live_sessions()) or bool(core is not None and core.btw.busy)
        if busy:
            if choice.required:
                raise RuntimeError(f"This message needs {choice.target.title()} mode ({choice.reason}), but another "
                                   "chat is still running. Wait for it or stop it, then send again.")
            return None
        try:
            runtime.set_profile(choice.target)
        except RuntimeError:
            if choice.required:
                raise
            return None
        return {"from": current, "to": choice.target, "reason": choice.reason}

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/#token={self.token}"

    def start(self) -> "Workbench":
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="workbench", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.stopping.set()
        if self.core is not None:
            self.core.btw.stop_all()
        self.httpd.shutdown()
        self.httpd.server_close()

    # ---------------------------------------------------------------- shared state
    def memory(self) -> Optional[Dict[str, Any]]:
        if self.runtime is not None:
            free = self.runtime.free_pct()
            return None if free is None else {"free_pct": free}
        if self.memory_probe is None:
            return None
        taken, value = self._memory_cache or (None, None)
        if taken is None or time.monotonic() - taken > 3.0:
            try:
                value = self.memory_probe()
            except Exception:
                value = None
            self._memory_cache = (time.monotonic(), value)
        return value

    def sessions(self):
        return self.core.list_sessions() if self.core is not None else self.store.list()

    def live_sessions(self):
        return [row["id"] for row in self.sessions() if row.get("live")]

    def stop_all_runs(self) -> None:
        self.core.btw.stop_all()
        for sid in self.live_sessions():
            try:
                self.core.stop(sid)
            except SessionError:
                pass

    def new_preview(self, session_id: str, rel: str) -> str:
        suffix = Path(rel).suffix.lower()
        if suffix not in PREVIEW_TYPES:
            raise WorkspaceError("only .html, .htm and .svg files can be previewed")
        self.store.open(session_id).workspace.resolve(rel, must_exist=True)
        cap = secrets.token_urlsafe(24)
        now = time.time()
        with self._preview_lock:
            self._previews = {k: v for k, v in self._previews.items() if v[2] > now}
            self._previews[cap] = (session_id, rel, now + PREVIEW_TTL_S)
        return f"/preview/{cap}"

    def preview(self, cap: str) -> Optional[Tuple[str, str]]:
        with self._preview_lock:
            entry = self._previews.get(cap)
        if entry is None or entry[2] < time.time():
            return None
        return entry[0], entry[1]

    def status(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"memory": self.memory(), "time": time.time(), "actions": self.core is not None,
                               "web_search": web_search_status(), "btw_busy": bool(self.core and self.core.btw.busy)}
        if self.runtime is not None:
            out["model"] = self.runtime.status()
        scheduler = getattr(self.core, "scheduler", None)
        if scheduler is not None:
            snap = scheduler.snapshot()
            out["slots"] = {"total": snap["slots"], "busy": len(snap["busy"]), "waiting": snap["waiting"],
                            "gear": snap["gear"]}
        return out


def _handler(app: Workbench):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "workbench"
        sys_version = ""

        def log_message(self, *args):
            pass

        # -------------------------------------------------------------- responses
        def _send(self, status: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None) -> None:
            headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                       "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY", **(extra or {})}
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for key, value in headers.items():
                if value is not None:
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj: Any) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json(status, {"error": message})

        # -------------------------------------------------------------- guards
        def _guard(self, needs_token: bool) -> bool:
            if self.headers.get("Host") not in app.allowed_hosts:
                self._error(403, "wrong host")
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin not in app.allowed_origins:
                self._error(403, "cross-site request refused")
                return False
            if needs_token:
                auth = self.headers.get("Authorization", "")
                given = auth[7:] if auth.startswith("Bearer ") else ""
                if not hmac.compare_digest(given.encode(), app.token.encode()):
                    self._error(401, "missing or wrong token")
                    return False
            return True

        def _body(self, *, max_bytes: int = MAX_BODY) -> Optional[Dict[str, Any]]:
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                self.close_connection = True
                self._error(415, "actions take a JSON body")
                return None
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length < 0 or length > max_bytes:
                self.close_connection = True  # the unread body must never be parsed as a next request
                self._error(413, "request body too large")
                return None
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._error(400, "body is not valid JSON")
                return None
            if not isinstance(data, dict):
                self._error(400, "body must be a JSON object")
                return None
            return data

        # -------------------------------------------------------------- methods
        def do_POST(self):
            if not self._guard(needs_token=True):
                return
            if app.core is None:
                self._error(405, "this workbench version is read-only")
                return
            req_path = urlsplit(self.path).path
            limit = MAX_MESSAGE_BODY if req_path.endswith(("/message", "/edit")) else MAX_BODY
            data = self._body(max_bytes=limit)
            if data is None:
                return
            try:
                self._action(req_path, data)
            except SideQuestionBusy as exc:
                self._error(409, str(exc))
            except (SessionError, WorkspaceError) as exc:
                self._error(400, str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_PUT(self):
            if self._guard(needs_token=True):
                self._error(405, "use POST")

        do_DELETE = do_PATCH = do_PUT

        def do_OPTIONS(self):
            if self._guard(needs_token=False):
                self._error(405, "no cross-origin access")

        def do_GET(self):
            url = urlsplit(self.path)
            path, query = url.path, parse_qs(url.query)
            if path in STATIC:
                if not self._guard(needs_token=False):
                    return
                name = STATIC[path]
                body = (WEB_ROOT / name).read_bytes()
                ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype.endswith("javascript"):
                    ctype += "; charset=utf-8"
                self._send(200, body, ctype, {"Content-Security-Policy": PAGE_CSP})
                return
            match = _PREVIEW_PATH.match(path)
            if match:
                if self._guard(needs_token=False):
                    self._preview(match.group(1))
                return
            if not path.startswith("/api/"):
                if self._guard(needs_token=False):
                    self._error(404, "not found")
                return
            if not self._guard(needs_token=True):
                return
            try:
                self._api(path, query)
            except (SessionError, WorkspaceError) as exc:
                self._error(400, str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass

        # -------------------------------------------------------------- reads
        def _api(self, path: str, query: Dict[str, Any]) -> None:
            if path == "/api/sessions":
                self._json(200, app.sessions())
                return
            if path == "/api/status":
                self._json(200, app.status())
                return
            if path == "/api/trash":
                self._json(200, app.store.trashed())
                return
            side = _SIDE_PATH.fullmatch(path)
            if side and not side[3] and app.core is not None:
                result = app.core.btw.get(side[1], side[2])
                if result is None:
                    self._error(404, "This side question is no longer available.")
                else:
                    self._json(200, result)
                return
            match = _SESSION_PATH.match(path)
            if not match:
                self._error(404, "not found")
                return
            sid, sub = match.group(1), match.group(2) or ""
            session = app.store.open(sid)
            since = int((query.get("since") or ["0"])[0] or 0)
            if sub == "":
                live = app.core is not None and app.core.is_live(sid)
                self._json(200, {**session.meta, "live": live})
            elif sub == "/events":
                self._json(200, session.events(since))
            elif sub == "/files":
                self._json(200, [{"path": p, "bytes": b} for p, b in session.workspace.files()])
            elif sub == "/file":
                rel = (query.get("path") or [""])[0]
                path_obj = session.workspace.resolve(rel, must_exist=True)
                if path_obj.stat().st_size > MAX_FILE_VIEW:
                    self._error(413, "file too large to view here")
                    return
                self._json(200, {"path": rel, "text": session.workspace.read_text(rel)})
            elif sub == "/attachment":
                rel = (query.get("path") or [""])[0]
                self._json(200, {"path": rel, "data_url": read_attachment_data_url(session.workspace, rel)})
            elif sub == "/live":
                if app.core is None:
                    self._json(200, {"agents": {}, "live": False, "time": time.time(), "seq": session.seq})
                else:
                    self._json(200, {**app.core.live_view(sid), "seq": session.seq})
            elif sub == "/stream":
                generation = (query.get("generation") or [None])[0]
                self._stream(EventCursor(session.events_path, since, generation))
            else:
                self._error(404, "not found")

        def _preview(self, cap: str) -> None:
            entry = app.preview(cap)
            if entry is None:
                self._error(404, "preview link expired; open it again from the file list")
                return
            sid, rel = entry
            try:
                workspace = app.store.open(sid).workspace
                path_obj = workspace.resolve(rel, must_exist=True)
                if path_obj.stat().st_size > MAX_PREVIEW:
                    self._error(413, "file too large to preview")
                    return
                text = workspace.read_text(rel)
                if rel.lower().endswith((".html", ".htm")):
                    # The sandboxed preview serves one document: inline local scripts (offline libraries too).
                    text, _missing = web_vendor.inline_local_scripts(workspace, rel, text)
                body = text.encode("utf-8")
            except (SessionError, WorkspaceError) as exc:
                self._error(400, str(exc))
                return
            ancestors = " ".join(sorted(app.allowed_origins))
            self._send(200, body, PREVIEW_TYPES[Path(rel).suffix.lower()],
                       {"Content-Security-Policy": f"{PREVIEW_CSP}; frame-ancestors {ancestors}",
                        "X-Frame-Options": None})

        # -------------------------------------------------------------- actions
        def _action(self, path: str, data: Dict[str, Any]) -> None:
            core, runtime = app.core, app.runtime
            if path == "/api/sessions":
                mode = data.get("mode", "ultra")
                if mode not in MODES:
                    raise SessionError(f"unknown mode {mode!r}")
                self._json(201, core.create_session(str(data.get("title") or ""), mode))
                return
            if path == "/api/trash/restore":
                self._json(200, {"id": core.restore_session(str(data.get("entry") or ""))})
                return
            if path == "/api/model/profile":
                if runtime is None:
                    self._error(404, "this workbench has no model control")
                    return
                if "profile" not in data:
                    self._error(400, "missing profile")
                    return
                if app.live_sessions() or core.btw.busy:
                    self._error(409, "Wait for the current run to finish or stop it before switching profiles.")
                    return
                try:
                    st = runtime.set_profile(data["profile"])
                except ValueError as exc:
                    self._error(400, str(exc))
                    return
                except RuntimeError as exc:
                    self._error(409, str(exc))
                    return
                self._json(202 if st.get("state") == "starting" else 200, st)
                return
            if path == "/api/model/settings":
                if runtime is None:
                    self._error(404, "this workbench has no model control")
                    return
                if "idle_unload_minutes" not in data:
                    self._error(400, "missing idle_unload_minutes")
                    return
                try:
                    self._json(200, runtime.set_idle_unload_minutes(data["idle_unload_minutes"]))
                except ValueError as exc:
                    self._error(400, str(exc))
                return
            if path in ("/api/model/start", "/api/model/release"):
                if runtime is None:
                    self._error(404, "this workbench has no model control")
                    return
                if path.endswith("start"):
                    self._json(200, runtime.start())
                    return
                live = app.live_sessions()
                if live and not data.get("force"):
                    self._error(409, f"{len(live)} session(s) still working; stop them first or force")
                    return
                if core.btw.busy and not data.get("force"):
                    self._error(409, "A side question is still running. Close it first or release the model again.")
                    return

                def release():
                    app.stop_all_runs()
                    end = time.monotonic() + 60
                    while (core.btw.busy or app.live_sessions()) and time.monotonic() < end:
                        time.sleep(0.5)
                    runtime.release()
                threading.Thread(target=release, name="model-release", daemon=True).start()
                self._json(202, dict(runtime.status(), releasing=True))
                return
            side = _SIDE_PATH.fullmatch(path)
            if side and side[3]:
                if data:
                    raise SessionError("side question cancellation takes an empty JSON object")
                core.btw.discard(side[1], side[2])
                self._json(200, {"ok": True})
                return
            match = _SESSION_PATH.match(path)
            if not match:
                self._error(404, "not found")
                return
            sid, sub = match.group(1), match.group(2) or ""
            if sub == "/btw":
                if data.keys() != {"text"}:
                    raise SessionError("side question takes only a text field")

                def check_ready():
                    if runtime is not None and runtime.state not in ("ready", "starting"):
                        raise SideQuestionBusy("Load the model from the status bar before asking a side question.")

                with app.send_lock:
                    result = core.btw.start(sid, data["text"], check_ready=check_ready)
                self._json(202, result)
            elif sub in ("/message", "/edit"):
                text = data.get("text")
                images = data.get("images")
                has_images = isinstance(images, list) and len(images) > 0
                if images is not None and not isinstance(images, list):
                    raise SessionError("images must be a list")
                if text is None and has_images:
                    text = ""
                if not isinstance(text, str) or (not text.strip() and not has_images):
                    raise SessionError("message must be non-empty text")
                if len(text) > MAX_MESSAGE_CHARS:
                    raise SessionError(f"message longer than {MAX_MESSAGE_CHARS} characters")
                fast = data.get("fast", False)
                if not isinstance(fast, bool):
                    raise SessionError("fast must be a boolean")
                seq = data.get("seq") if sub == "/edit" else None
                if sub == "/edit" and (isinstance(seq, bool) or not isinstance(seq, int) or seq < 1):
                    raise SessionError("seq must be a positive integer")
                # One send at a time from the profile decision to the run being registered, so two messages
                # cannot both pass the busy check and leave a run on the wrong engine profile.
                with app.send_lock:
                    switched = None
                    if runtime is not None:
                        # The engine profile follows the message (see auto_profile): nobody picks it by hand.
                        if has_images and app.store.open(sid).meta.get("mode") == "ultra":
                            self._error(409, "Ultra chats run on 5 slots and cannot read images. "
                                             "Start a Chat or Work session to attach images.")
                            return
                        try:
                            switched = app.auto_switch_profile(sid, effort=data.get("effort"), has_images=has_images,
                                                               edit_seq=seq if (sub == "/edit" and images is None) else None)
                        except RuntimeError as exc:
                            self._error(409, str(exc))
                            return
                        if runtime.state == "safety_stopped":
                            self._error(409, "the memory guard stopped the model; load it again when memory allows")
                            return
                        if runtime.state in ("offline", "error"):
                            runtime.start()
                        runtime.touch()
                    if sub == "/edit":
                        res = core.edit_message(sid, seq, text, require_team=bool(data.get("require_team", False)),
                                                effort=data.get("effort"),
                                                web_search=bool(data.get("web_search", False)), fast=fast,
                                                images=images)
                    else:
                        res = core.send_message(sid, text, require_team=bool(data.get("require_team", False)),
                                                effort=data.get("effort"),
                                                web_search=bool(data.get("web_search", False)), fast=fast,
                                                images=images)
                if switched and isinstance(res, dict):
                    res = dict(res, profile_switch=switched)
                self._json(202, res)
            elif sub == "/stop":
                core.stop(sid)
                self._json(200, {"ok": True})
            elif sub == "/pause":
                core.pause(sid)
                self._json(200, {"ok": True})
            elif sub == "/resume":
                core.resume(sid)
                self._json(200, {"ok": True})
            elif sub == "/mode":
                self._json(200, core.set_mode(sid, str(data.get("mode") or "")))
            elif sub == "/rename":
                title = str(data.get("title") or "").strip()
                if not title:
                    raise SessionError("title must not be empty")
                self._json(200, core.rename(sid, title))
            elif sub == "/delete":
                self._json(200, {"trash_entry": core.delete_session(sid)})
            elif sub == "/preview":
                self._json(200, {"url": app.new_preview(sid, str(data.get("path") or ""))})
            else:
                self._error(404, "not found")

        def _stream(self, cursor: EventCursor) -> None:
            """Follow new event lines and explicitly invalidate clients when history is rewritten."""
            events = cursor.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Transfer-Encoding", "chunked")
            if events is not None and cursor.generation is not None:
                self.send_header("X-Event-Log", cursor.generation)
            self.end_headers()
            last_beat = time.monotonic()
            # Safari/WebKit buffers small chunked application/x-ndjson frames (~1-2 KB) before handing
            # them to fetch().body.getReader(); trailing JSON whitespace on the batch's final line
            # stays 100% valid single-line JSON while flushing Safari's buffer immediately.
            safari_pad = b" " * 2048

            def chunk(data: bytes) -> None:
                self.wfile.write(hex(len(data))[2:].encode() + b"\r\n" + data + b"\r\n")
                self.wfile.flush()
            while not app.stopping.is_set():
                if events is None:
                    chunk(b'{"type":"session_rewound"}' + safari_pad + b"\n")
                    break
                for idx, event in enumerate(events):
                    line = json.dumps(event, ensure_ascii=False, default=str).encode("utf-8")
                    if idx == len(events) - 1 and len(line) < 2048:
                        line += safari_pad
                    chunk(line + b"\n")
                if events:
                    last_beat = time.monotonic()
                elif time.monotonic() - last_beat > 10:
                    chunk(b'{"type": "heartbeat"}' + safari_pad + b"\n")
                    last_beat = time.monotonic()
                if app.stopping.wait(0.2):
                    break
                events = cursor.read()
            self.wfile.write(b"0\r\n\r\n")
    return Handler
