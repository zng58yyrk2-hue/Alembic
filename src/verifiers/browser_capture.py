"""Offline, sandboxed multi-frame webpage capture with headless Google Chrome (V7 Phase 3-1).

Four independent layers keep a rendered page away from the network and the user's files:

1. Kernel (Seatbelt): ``(deny default)``, ``(deny network*)``, ``/Users`` unreadable, writes only inside a
   fresh temp dir, Chrome bundle read-only, exec limited to Chrome's own helpers, and ``mach-lookup``
   limited to a tiny allow-list found empirically (``MACH_ALLOW``). A hard block-list (``MACH_BLOCK``) of
   services that could reach the network or escape on Chrome's behalf is denied last, whatever else says.
2. Browser: every host name resolves to nothing, all traffic is forced through a dead loopback proxy
   (loopback included), background networking/updates/sync/telemetry are off.
3. Request interception: the page is served by this module over the DevTools ``Fetch`` domain from a
   reserved ``.invalid`` origin; every other request is failed before it reaches Chrome's network stack.
4. Page: a strict Content-Security-Policy (header + injected meta) allows only inline code and
   ``data:``/``blob:`` resources.

Chrome is driven over ``--remote-debugging-pipe`` (fds 3/4, no TCP port). A canary self-check must pass
once per process before any capture is allowed; when it fails, or Chrome is missing, capture fails closed.

Chrome's own sandbox cannot run inside ours (macOS refuses nested ``sandbox_apply`` with EPERM), so Chrome
runs with ``--no-sandbox`` and the outer Seatbelt profile is the only kernel boundary for all its processes.
See docs/PHASE3_1_SECURE_CAPTURE.md for the measurements behind every rule.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------------------------- limits
MAX_HTML_BYTES = 4 * 1024 * 1024          # pages with an inlined offline library (three.js is ~2 MiB)
MAX_VIEWPORT = 1600
MAX_FRAMES = 8
MAX_FRAME_TIME_MS = 30_000
MAX_CLICKS = 8
MAX_PNG_BYTES = 8 * 1024 * 1024
MAX_TOTAL_PNG_BYTES = 32 * 1024 * 1024
MAX_MESSAGE_BYTES = 16 * 1024 * 1024          # one DevTools message (a 1600x1600 PNG is far smaller)
MAX_PROTOCOL_BYTES = 96 * 1024 * 1024         # everything Chrome may send us during one capture
MAX_ERRORS = 40
MAX_ERROR_CHARS = 400
DEFAULT_TIMEOUT_S = 20.0
DEFAULT_MAX_PROCESSES = 24
DEFAULT_MAX_RSS_MB = 1536
DEFAULT_MAX_DISK_MB = 256
MAX_FILE_MB = 64                              # RLIMIT_FSIZE for every Chrome process
STARTUP_TIMEOUT_S = 10.0
CANARY_TIMEOUT_S = 25.0
DEFAULT_FRAME_TIMES_MS = (500, 1500, 3000, 5000)
MAX_CONCURRENT_CAPTURES = 2                   # each headless Chrome is ~0.55 GB summed RSS (measured)

PAGE_ORIGIN = "https://capture.qwen4.invalid"
PAGE_URL = PAGE_ORIGIN + "/index.html"
CSP = ("default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' data: blob:; "
       "style-src 'unsafe-inline' data: blob:; img-src data: blob:; font-src data: blob:; media-src data: blob:; "
       "connect-src data: blob:; worker-src blob:; child-src blob: data:; frame-src blob: data:; "
       "object-src 'none'; base-uri 'none'; form-action 'none'; manifest-src 'none'")

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
CHROME_APPS = (Path("/Applications/Google Chrome.app"),)
_RENDEZVOUS = "com.google.Chrome.MachPortRendezvousServer."

# ------------------------------------------------------------------------------------ Seatbelt policy
# Each entry was added only after Chrome failed without it (sandbox denial log + crash report).
MACH_ALLOW: Dict[str, str] = {
    "com.apple.windowserver.active":
        "Chrome's macOS headless mode still creates (never shown) AppKit windows; without a WindowServer "
        "connection the browser segfaults in -[NSWindow _close] right after the first page.",
    "com.apple.coreservices.launchservicesd":
        "HIServices TransformProcessType/_RegisterApplication calls abort() at startup without it. Launching "
        "other apps through it also needs com.apple.lsd.mapdb, which stays blocked (measured).",
}
# Chrome's own parent<->child Mach port exchange. Only the name of *this* browser process (its exact pid,
# passed as the BROWSER_PID parameter) may be registered or looked up, never another Chrome's.
RENDEZVOUS_REASON = ("Chrome's own browser<->helper port exchange (bootstrap_check_in FATALs without it); "
                     "restricted to this browser's exact pid")

# Services that could reach the network, launch something outside the sandbox, or hand out the user's
# secrets on Chrome's behalf. They must never appear in MACH_ALLOW; the profile also denies them last.
MACH_BLOCK: Dict[str, str] = {
    "com.apple.nsurlsessiond": "performs background HTTP uploads/downloads for its callers",
    "com.apple.nsurlstorage-cache": "shared URL cache daemon that revalidates and stores web responses",
    "com.apple.mDNSResponder": "DNS and Bonjour resolution; a single lookup is network egress (DNS exfiltration)",
    "com.apple.mDNSResponderHelper": "privileged helper of the DNS resolver",
    "com.apple.dnssd.service": "DNS-SD (Bonjour) browse/register sends multicast traffic",
    "com.apple.trustd": "certificate evaluation fetches OCSP/CRL/intermediate certificates over the network",
    "com.apple.trustd.agent": "per-user trustd; same network fetches as trustd",
    "com.apple.networkd": "system networking daemon (Network.framework connections and proxies)",
    "com.apple.networkd_privileged": "privileged half of networkd",
    "com.apple.nehelper": "NetworkExtension helper (VPN, content filters, per-app networking)",
    "com.apple.nesessionmanager": "starts VPN / network-extension sessions",
    "com.apple.symptomsd": "network diagnostics daemon that probes connectivity",
    "com.apple.usymptomsd": "user-level network diagnostics",
    "com.apple.networkscored": "network quality scoring (probes)",
    "com.apple.SystemConfiguration.configd": "network configuration; can trigger VPN/dial-on-demand",
    "com.apple.SystemConfiguration.SCNetworkReachability": "reachability probes",
    "com.apple.SystemConfiguration.PPPController": "dials PPP/VPN connections",
    "com.apple.SystemConfiguration.DNSConfiguration": "DNS resolver configuration feeding name lookups",
    "com.apple.cfnetwork.cfnetworkagent": "fetches proxy auto-config (PAC) scripts from the network",
    "com.apple.cfnetwork.AuthBrokerAgent": "performs network authentication for CFNetwork",
    "com.apple.AppSSO.service-xpc": "single-sign-on extensions that talk to identity servers",
    "com.apple.airportd": "Wi-Fi control and scanning",
    "com.apple.apsd": "Apple Push Notification service connection",
    "com.apple.cloudd": "CloudKit sync over the network",
    "com.apple.bird": "iCloud Drive sync over the network",
    "com.apple.geod": "maps/geocoding network requests",
    "com.apple.locationd.desktop.registration": "location services (Wi-Fi based lookups)",
    "com.apple.CoreLocation.agent": "location services agent",
    "com.apple.parsecd": "Spotlight/Siri suggestions network queries",
    "com.apple.mobileassetd": "downloads system assets",
    "com.apple.mobileassetd.v2": "downloads system assets",
    "com.apple.softwareupdated": "software update downloads",
    "com.apple.analyticsd": "diagnostics/telemetry collection later submitted to Apple",
    "com.apple.lsd.mapdb": "LaunchServices database; with it a sandboxed process launched TextEdit outside "
                           "the sandbox in our probe, so any app (e.g. a browser with a URL) could be started",
    "com.apple.lsd.modifydb": "registers URL/file handlers in LaunchServices",
    "com.apple.coreservices.appleevents": "Apple Events can tell an app outside the sandbox to open a URL",
    "com.apple.SafariLaunchAgent": "launches Safari outside the sandbox, with full network access",
    "com.apple.pasteboard.1": "clipboard: could read the user's secrets or plant content",
    "com.apple.SecurityServer": "keychain access (the user's saved passwords and keys)",
    "com.apple.securityd.xpc": "keychain access (the user's saved passwords and keys)",
    "com.apple.ctkd.token-client": "smart-card / token credentials",
    "com.apple.metadata.mds": "Spotlight index: reveals names and contents of files under /Users",
    "com.apple.spotlight.IndexAgent": "Spotlight indexing agent",
    "com.apple.coreservices.sharedfilelistd.xpc": "recent documents/servers lists (private)",
}
MACH_BLOCK_PREFIXES: Dict[str, str] = {
    "com.google.Keystone": "Google Software Update; downloads and installs from the network",
    "com.google.GoogleUpdater": "Google Updater; downloads and installs from the network",
}

# Helpers Chrome may exec. Alerts helpers (notification centre), GoogleUpdater and the app-shim loaders are
# deliberately absent.
ALLOWED_HELPERS = (
    "Google Chrome Helper",
    "Google Chrome Helper (Renderer)",
    "Google Chrome Helper (GPU)",
    "Google Chrome Helper (Aperitif)",
    "Google Chrome Helper (Aperitif Renderer)",
    "Google Chrome Helper (Aperitif GPU)",
)

# Two programs Chrome starts on every launch even with --disable-crash-reporter: its crash handler and the
# system's MDM-profile probe. Denied, the Chrome child that tried to start them crashes and macOS shows a
# "Google Chrome quit unexpectedly" dialog (about 2 per capture, measured 2026-12-08). Allowed, they run inside this
# same profile - still no network, no /Users, no Mach services beyond MACH_ALLOW - so the dialog goes away and
# nothing new leaves the sandbox. Approved by the user on 2026-12-08 (V7_TODO 3-7).
CRASHPAD_HANDLER = "chrome_crashpad_handler"
CAPTURE_PREFIX = "qwen4_capture_"  # temp dirs are CAPTURE_PREFIX + "<owner pid>_" + random
SYSTEM_QUIET_EXEC = ("/usr/bin/profiles",)


@dataclass(frozen=True)
class ChromeInstall:
    app: Path          # /Applications/Google Chrome.app
    executable: Path   # .../Contents/MacOS/Google Chrome
    version_dir: Path  # resolved .../Google Chrome Framework.framework/Versions/<version>
    helpers: Tuple[Path, ...]
    quiet_exec: Tuple[Path, ...] = ()  # CRASHPAD_HANDLER and SYSTEM_QUIET_EXEC that exist on this machine

    def fingerprint(self) -> str:
        st = os.stat(self.executable)
        return f"{self.executable}|{self.version_dir.name}|{st.st_mtime_ns}|{st.st_size}"


def find_chrome(candidates: Sequence[Path] = CHROME_APPS) -> Optional[ChromeInstall]:
    """Locate a real (non-symlinked) Google Chrome bundle and the helper executables we allow."""
    for app in candidates:
        exe = app / "Contents/MacOS" / app.stem
        try:
            if not (exe.is_file() and os.access(exe, os.X_OK) and Path(os.path.realpath(exe)) == exe):
                continue
            framework = app / "Contents/Frameworks" / f"{app.stem} Framework.framework"
            version_dir = Path(os.path.realpath(framework / "Versions/Current"))
            if not str(version_dir).startswith(str(framework) + "/Versions/") or not version_dir.is_dir():
                continue
            helpers = []
            for name in ALLOWED_HELPERS:
                helper = version_dir / "Helpers" / f"{name}.app" / "Contents/MacOS" / name
                if helper.is_file() and Path(os.path.realpath(helper)) == helper:
                    helpers.append(helper)
            if helpers:
                quiet = []
                crashpad = version_dir / "Helpers" / CRASHPAD_HANDLER
                for path in (crashpad, *(Path(p) for p in SYSTEM_QUIET_EXEC)):
                    if path.is_file() and Path(os.path.realpath(path)) == path:
                        quiet.append(path)
                return ChromeInstall(app, exe, version_dir, tuple(helpers), tuple(quiet))
        except OSError:
            continue
    return None


def _sb_string(value: str) -> str:
    if not value or any(ch in value for ch in '"\\\n\r\x00'):
        raise ValueError("path not representable in a Seatbelt string literal")
    return f'"{value}"'


def mach_name_blocked(name: str) -> bool:
    return name in MACH_BLOCK or any(name.startswith(p) for p in MACH_BLOCK_PREFIXES)


def build_browser_profile(tmp_dir: str, chrome: ChromeInstall, *, mach_allow: Optional[Dict[str, str]] = None,
                          _extra_exec: Sequence[str] = (), _loopback_network: bool = False) -> str:
    """Seatbelt profile for one capture. ``BROWSER_PID`` must be passed with ``sandbox-exec -D``.

    ``_extra_exec`` and ``_loopback_network`` exist only so tests can probe this exact profile with a
    shell tool or weaken one layer against a loopback decoy; production code never sets them.
    """
    allow = dict(MACH_ALLOW if mach_allow is None else mach_allow)
    bad = sorted(n for n in allow if mach_name_blocked(n))
    if bad:
        raise ValueError(f"block-listed Mach services in allow-list: {bad}")
    tmp = os.path.realpath(tmp_dir)
    if not tmp.startswith("/private/tmp/") and not tmp.startswith("/private/var/folders/"):
        raise ValueError("capture temp dir must live under /private/tmp or /private/var/folders")
    exec_rules = "\n".join(f"    (literal {_sb_string(str(p))})"
                           for p in (chrome.executable, *chrome.helpers, *chrome.quiet_exec))
    # Programs outside the Chrome bundle must also be readable to be exec'd (one literal each, never a subpath).
    quiet_read = "".join(f"\n    (literal {_sb_string(str(p))})" for p in chrome.quiet_exec
                         if not str(p).startswith(str(chrome.app) + "/"))
    extra_exec = "".join(f"\n    (literal {_sb_string(p)})" for p in _extra_exec)
    extra_read = "".join(f"\n    (literal {_sb_string(p)})" for p in _extra_exec)
    if _extra_exec:
        extra_exec += '\n    (subpath "/Library/Developer/CommandLineTools")'
        extra_read += '\n    (subpath "/Library/Developer/CommandLineTools")'
    mach_rules = "\n".join(f"    (global-name {_sb_string(n)})" for n in sorted(allow))
    block_rules = "\n".join(f"    (global-name {_sb_string(n)})" for n in sorted(MACH_BLOCK))
    block_rules += "".join(f"\n    (global-name-prefix {_sb_string(p)})" for p in sorted(MACH_BLOCK_PREFIXES))
    rendezvous = f'(string-append {_sb_string(_RENDEZVOUS)} (param "BROWSER_PID"))'
    loopback = '\n(allow network-outbound (remote ip "localhost:*"))' if _loopback_network else ""
    return f""";; qwen4 browser capture profile (generated by src/verifiers/browser_capture.py)
(version 1)
(deny default)
(import "system.sb")
(allow process-fork)
(allow process-exec
{exec_rules}{extra_exec}
)
(allow process-info* (target same-sandbox))
(allow signal (target same-sandbox))
(allow file-read-metadata)
(allow file-read*
    (subpath "/usr/lib")
    (subpath "/usr/share")
    (subpath "/System/Library")
    (subpath "/Library/Fonts")
    (literal "/dev/null")
    (literal "/dev/urandom")
    (literal "/dev/random")
    (subpath {_sb_string(str(chrome.app))})
    (subpath {_sb_string(tmp)}){quiet_read}{extra_read}
)
(allow file-write*
    (subpath {_sb_string(tmp)})
    (literal "/dev/null")
)
(deny file-read* file-write* (subpath "/Users"))
(deny mach-lookup)
(allow mach-lookup
{mach_rules}
    (global-name {rendezvous})
)
(allow mach-register (global-name {rendezvous}))
(deny mach-lookup
{block_rules}
)
(deny lsopen)
(deny appleevent-send)
(deny network*)
;; Chrome's ProcessSingleton binds an AF_UNIX socket in its temp dir; path filters never match IP sockets.
(allow network-bind (subpath {_sb_string(tmp)})){loopback}
"""


# ----------------------------------------------------------------------------------------- page layer
def inject_csp_meta(html: str) -> str:
    meta = f'<meta http-equiv="Content-Security-Policy" content="{CSP}">'
    head = re.search(r"<head\b[^>]*>", html, re.I)
    if head:
        return html[:head.end()] + meta + html[head.end():]
    root = re.search(r"<html\b[^>]*>", html, re.I)
    if root:
        return html[:root.end()] + "<head>" + meta + "</head>" + html[root.end():]
    doctype = re.match(r"\s*<!doctype[^>]*>", html, re.I)
    at = doctype.end() if doctype else 0
    return html[:at] + "<head>" + meta + "</head>" + html[at:]


# ----------------------------------------------------------------------------------------- PNG checks
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def validate_png(data: bytes, width: Optional[int] = None, height: Optional[int] = None,
                 max_bytes: int = MAX_PNG_BYTES) -> Tuple[int, int]:
    """Walk every chunk (length, CRC); require IHDR first, IEND last and exact dimensions when given."""
    if not isinstance(data, (bytes, bytearray)) or not 57 <= len(data) <= max_bytes:
        raise ValueError("PNG size out of bounds")
    if not data.startswith(_PNG_SIGNATURE):
        raise ValueError("PNG signature missing")
    pos, chunks, dims = 8, 0, None
    while True:
        if pos + 12 > len(data) or chunks > 20_000:
            raise ValueError("PNG truncated")
        length = int.from_bytes(data[pos:pos + 4], "big")
        kind = bytes(data[pos + 4:pos + 8])
        end = pos + 12 + length
        if length > len(data) or end > len(data):
            raise ValueError("PNG chunk overruns data")
        body = data[pos + 8:pos + 8 + length]
        if zlib.crc32(kind + body) & 0xFFFFFFFF != int.from_bytes(data[end - 4:end], "big"):
            raise ValueError("PNG chunk CRC mismatch")
        if chunks == 0:
            if kind != b"IHDR" or length != 13:
                raise ValueError("PNG must start with IHDR")
            dims = (int.from_bytes(body[0:4], "big"), int.from_bytes(body[4:8], "big"))
        chunks += 1
        pos = end
        if kind == b"IEND":
            if length != 0 or pos != len(data):
                raise ValueError("PNG data after IEND")
            break
    if dims is None or (width is not None and dims != (width, height)):
        raise ValueError("PNG dimensions mismatch")
    return dims


# -------------------------------------------------------------------------------------------- results
@dataclass
class CapturedFrame:
    at_ms: int
    png: bytes
    sha256: str


@dataclass
class CaptureResult:
    ok: bool
    reason: str = ""                       # host-owned, safe to log
    frames: List[CapturedFrame] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)          # page-controlled text: data, never log
    blocked_requests: int = 0
    blocked_urls: List[str] = field(default_factory=list)    # page-controlled text
    popups_blocked: int = 0
    dialogs_dismissed: int = 0
    clicks: List[Dict[str, Any]] = field(default_factory=list)
    startup_s: float = 0.0
    elapsed_s: float = 0.0
    peak_rss_mb: float = 0.0
    peak_processes: int = 0
    lingering_processes: int = 0           # processes of the group still alive after cleanup (want 0)
    probe: Any = None                      # canary/test-only page probe value
    layout: Optional[Dict[str, Any]] = None

    def summary(self) -> Dict[str, Any]:
        return {"ok": self.ok, "reason": self.reason, "frames": [(f.at_ms, len(f.png)) for f in self.frames],
                "errors": len(self.errors), "blocked_requests": self.blocked_requests,
                "popups_blocked": self.popups_blocked, "startup_s": round(self.startup_s, 2),
                "elapsed_s": round(self.elapsed_s, 2), "peak_rss_mb": round(self.peak_rss_mb, 1),
                "peak_processes": self.peak_processes}


class _Abort(Exception):
    """Host-owned stop reason (timeout, cancel, limit, crash)."""


# ---------------------------------------------------------------------------------- browser + DevTools
_LAUNCH_SH = ('p="$1"; i="$2"; o="$3"; c="$4"; f="$5"; shift 5; '
              'ulimit -c 0 && ulimit -t "$c" && ulimit -f "$f" && '
              'exec /usr/bin/sandbox-exec -D BROWSER_PID=$$ -p "$p" "$@" 3<&"$i" 4>&"$o"')


def _chrome_flags(tmp: str, width: int, height: int, proxy_port: int, *, browser_layer: bool = True) -> List[str]:
    flags = [
        "--headless", "--no-sandbox",            # nested Seatbelt is impossible; our profile is the boundary
        "--remote-debugging-pipe",
        f"--user-data-dir={tmp}/profile", f"--disk-cache-dir={tmp}/cache",
        "--no-first-run", "--no-default-browser-check", "--use-mock-keychain",
        "--disable-background-networking", "--disable-component-update", "--disable-sync",
        "--disable-default-apps", "--disable-extensions", "--disable-component-extensions-with-background-pages",
        "--disable-breakpad", "--disable-crash-reporter", "--disable-domain-reliability",
        "--disable-client-side-phishing-detection", "--metrics-recording-only", "--no-pings",
        "--disable-field-trial-config", "--disable-search-engine-choice-screen", "--deny-permission-prompts",
        "--disable-notifications", "--mute-audio", "--hide-scrollbars", "--disable-gpu",
        # WebGL drawn in software (SwiftShader) inside the same Seatbelt profile: no GPU process or Metal services
        # are opened. Without it 3D pages captured blank and check_visual could only say "unavailable" (12-12).
        "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
        "--disable-renderer-backgrounding", "--disable-background-timer-throttling",
        "--disable-backgrounding-occluded-windows", "--disable-hang-monitor",
        "--disable-features=Translate,MediaRouter,DialMediaRouteProvider,OptimizationHints,"
        "AutofillServerCommunication,CertificateTransparencyComponentUpdater,InterestFeedContentSuggestions,"
        "PrivacySandboxSettings4,NetworkTimeServiceQuerying,SafeBrowsingBetterTelemetry,SpareRendererForSitePerProcess,"
        "SystemNotifications,NativeNotifications,MacNotificationServiceUN",   # no exec of the Alerts helper
        "--renderer-process-limit=2", "--js-flags=--max-old-space-size=256",
        f"--window-size={width},{height}", "--force-device-scale-factor=1",
    ]
    if browser_layer:
        flags += ["--host-resolver-rules=MAP * ~NOTFOUND", f"--proxy-server=http://127.0.0.1:{proxy_port}",
                  "--proxy-bypass-list=<-loopback>", "--webrtc-ip-handling-policy=disable_non_proxied_udp"]
    return flags + ["about:blank"]


def _write_chrome_preferences(user_data_dir: str) -> None:
    """Fresh-profile preferences: no speculative DNS/preconnect, every permission and popup denied."""
    deny = {k: 2 for k in ("notifications", "geolocation", "media_stream", "media_stream_mic",
                           "media_stream_camera", "popups", "automatic_downloads", "midi_sysex", "clipboard",
                           "sensors", "usb_guard", "serial_guard", "hid_guard", "bluetooth_guard",
                           "file_system_write_guard", "local_fonts", "idle_detection", "window_placement")}
    prefs = {"net": {"network_prediction_options": 2},
             "webrtc": {"ip_handling_policy": "disable_non_proxied_udp", "multiple_routes_enabled": False,
                        "nonproxied_udp_enabled": False},
             "profile": {"default_content_setting_values": deny},
             "download": {"prompt_for_download": False, "default_directory": os.path.join(user_data_dir, "dl")},
             "safebrowsing": {"enabled": False}, "search": {"suggest_enabled": False},
             "alternate_error_pages": {"enabled": False}, "translate": {"enabled": False}}
    default = os.path.join(user_data_dir, "Default")
    os.makedirs(default, mode=0o700, exist_ok=True)
    with open(os.path.join(default, "Preferences"), "w", encoding="utf-8") as fh:
        json.dump(prefs, fh)


def _process_stats(pgid: int) -> Tuple[int, float]:
    try:
        out = subprocess.run(["/bin/ps", "-A", "-o", "pgid=,rss="], capture_output=True, text=True,
                             timeout=2.0).stdout
    except (OSError, subprocess.SubprocessError):
        return 0, 0.0
    count, rss_kb = 0, 0
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == str(pgid):
            count += 1
            rss_kb += int(parts[1]) if parts[1].isdigit() else 0
    return count, rss_kb / 1024.0


def _strays(tmp: str) -> List[int]:
    """Our processes, outside the Chrome group, whose command line names this capture's private temp dir.

    chrome_crashpad_handler (allowed since 3-7) starts its own process group, so killing Chrome's group misses it;
    it is still inside the same Seatbelt profile, but it must not outlive the capture."""
    marker = os.path.realpath(tmp)
    try:
        out = subprocess.run(["/bin/ps", "-A", "-o", "pid=,uid=,command="], capture_output=True, text=True,
                             timeout=2.0).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pids = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if (len(parts) == 3 and parts[0].isdigit() and parts[1] == str(os.getuid()) and marker in parts[2]
                and int(parts[0]) != os.getpid() and not parts[2].startswith("/bin/ps")):
            pids.append(int(parts[0]))
    return pids


def _dir_size_mb(root: str, cap_entries: int = 20_000) -> float:
    total, seen, stack = 0, 0, [root]
    while stack and seen < cap_entries:
        try:
            with os.scandir(stack.pop()) as it:
                for entry in it:
                    seen += 1
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total / (1024 * 1024)


class _Browser:
    """One sandboxed Chrome process group and a single-threaded DevTools pipe client."""

    def __init__(self, chrome: ChromeInstall, tmp: str, *, width: int, height: int, deadline: float,
                 cancel_event=None, max_processes: int = DEFAULT_MAX_PROCESSES,
                 max_rss_mb: float = DEFAULT_MAX_RSS_MB, max_disk_mb: float = DEFAULT_MAX_DISK_MB,
                 layers: Optional[Dict[str, bool]] = None, _extra_exec: Sequence[str] = ()):
        self.chrome, self.tmp, self.width, self.height = chrome, tmp, width, height
        self.deadline, self.cancel_event = deadline, cancel_event
        self.max_processes, self.max_rss_mb, self.max_disk_mb = max_processes, max_rss_mb, max_disk_mb
        self.layers = dict(layers or {})
        self._extra_exec = tuple(_extra_exec)
        self.proc: Optional[subprocess.Popen] = None
        self._wfd = self._rfd = -1
        self._out = bytearray()
        self._buf = bytearray()
        self._read_total = 0
        self._next_id = 0
        self._responses: Dict[int, dict] = {}
        self._ignored: set = set()
        self.handlers: Dict[str, Callable[[dict], None]] = {}
        self.peak_processes, self.peak_rss_mb = 0, 0.0
        self._next_stats = 0.0
        self._next_disk = 0.0
        self._proxy_sock: Optional[socket.socket] = None

    # -- lifecycle
    def start(self) -> None:
        # Reserve a loopback port without listening on it: a guaranteed-dead proxy target.
        self._proxy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._proxy_sock.bind(("127.0.0.1", 0))
        proxy_port = self._proxy_sock.getsockname()[1]
        profile = build_browser_profile(self.tmp, self.chrome, _extra_exec=self._extra_exec,
                                        _loopback_network=not self.layers.get("seatbelt_network", True))
        if self.layers.get("preferences", True):
            _write_chrome_preferences(os.path.join(self.tmp, "profile"))
        cmd_r, cmd_w = os.pipe()
        resp_r, resp_w = os.pipe()
        # RLIMIT_CPU counts every thread. Software WebGL keeps all cores busy, so a wall-time-sized budget ran out
        # after ~4 s and the page lost its WebGL context (12-12). The wall-clock deadline above still ends the run.
        cpu_s = max(5, int(self.deadline - time.monotonic()) + 5) * max(1, os.cpu_count() or 1)
        env = {"PATH": "/usr/bin:/bin", "HOME": self.tmp, "TMPDIR": self.tmp + "/",
               "MAC_CHROMIUM_TMPDIR": self.tmp, "LANG": "en_US.UTF-8"}
        args = ["/bin/sh", "-c", _LAUNCH_SH, "qwen4-capture", profile, str(cmd_r), str(resp_w), str(cpu_s),
                str(MAX_FILE_MB * 2048), str(self.chrome.executable)]
        args += _chrome_flags(self.tmp, self.width, self.height, proxy_port,
                              browser_layer=self.layers.get("browser_flags", True))
        try:
            with open(os.path.join(self.tmp, "chrome-stderr.log"), "wb") as err:
                self.proc = subprocess.Popen(args, cwd=self.tmp, env=env, stdin=subprocess.DEVNULL,
                                             stdout=subprocess.DEVNULL, stderr=err, pass_fds=(cmd_r, resp_w),
                                             start_new_session=True)
        finally:
            os.close(cmd_r)
            os.close(resp_w)
        self._wfd, self._rfd = cmd_w, resp_r
        os.set_blocking(self._wfd, False)
        os.set_blocking(self._rfd, False)

    def close(self) -> int:
        """Kill the whole process group, reap it, and return how many processes still linger (0 = clean)."""
        proc, lingering = self.proc, 0
        if proc is not None:
            give_up = time.monotonic() + 3.0
            while True:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                proc.poll()
                lingering = _process_stats(proc.pid)[0]
                if (proc.returncode is not None and lingering == 0) or time.monotonic() >= give_up:
                    break
                time.sleep(0.05)
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
            give_up = time.monotonic() + 2.0
            while True:
                strays = _strays(self.tmp)
                for pid in strays:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                if not strays or time.monotonic() >= give_up:
                    lingering += len(strays)
                    break
                time.sleep(0.05)
        for fd in (self._wfd, self._rfd):
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self._wfd = self._rfd = -1
        if self._proxy_sock is not None:
            self._proxy_sock.close()
            self._proxy_sock = None
        return lingering

    # -- protocol
    def send(self, method: str, params: Optional[dict] = None, session: Optional[str] = None,
             ignore_reply: bool = False) -> int:
        self._next_id += 1
        msg: Dict[str, Any] = {"id": self._next_id, "method": method, "params": params or {}}
        if session:
            msg["sessionId"] = session
        self._out += json.dumps(msg, separators=(",", ":")).encode("utf-8") + b"\0"
        if ignore_reply:
            self._ignored.add(self._next_id)
        return self._next_id

    def call(self, method: str, params: Optional[dict] = None, session: Optional[str] = None,
             timeout: float = 10.0) -> dict:
        msg_id = self.send(method, params, session)
        end = min(self.deadline, time.monotonic() + timeout)
        while msg_id not in self._responses:
            if time.monotonic() >= end:
                raise _Abort("timeout" if end >= self.deadline else f"page unresponsive ({method})")
            self.pump(min(0.1, max(0.0, end - time.monotonic())))
        reply = self._responses.pop(msg_id)
        if "error" in reply:
            raise _Abort(f"{method} failed")
        return reply.get("result") or {}

    def wait_until(self, predicate: Callable[[], bool], until: float) -> bool:
        while not predicate():
            if time.monotonic() >= until:
                return False
            self.pump(min(0.1, max(0.0, until - time.monotonic())))
        return True

    def sleep_until(self, until: float) -> None:
        self.wait_until(lambda: False, until)

    def pump(self, wait: float) -> None:
        self._watchdog()
        wlist = [self._wfd] if self._out else []
        try:
            readable, writable, _ = select.select([self._rfd], wlist, [], max(0.0, wait))
        except InterruptedError:
            return
        if writable:
            try:
                written = os.write(self._wfd, bytes(self._out[:65536]))
                del self._out[:written]
            except BlockingIOError:
                pass
            except OSError:
                raise _Abort("browser exited")
        if readable:
            try:
                chunk = os.read(self._rfd, 1 << 20)
            except BlockingIOError:
                return
            if not chunk:
                raise _Abort("browser exited")
            self._read_total += len(chunk)
            if self._read_total > MAX_PROTOCOL_BYTES:
                raise _Abort("protocol output limit exceeded")
            self._buf += chunk
            while True:
                cut = self._buf.find(b"\0")
                if cut < 0:
                    if len(self._buf) > MAX_MESSAGE_BYTES:
                        raise _Abort("protocol message limit exceeded")
                    break
                raw = bytes(self._buf[:cut])
                del self._buf[:cut + 1]
                try:
                    msg = json.loads(raw)
                except ValueError:
                    raise _Abort("malformed protocol message")
                if "id" in msg:
                    if msg["id"] in self._ignored:
                        self._ignored.discard(msg["id"])
                    else:
                        self._responses[msg["id"]] = msg
                elif isinstance(msg.get("method"), str):
                    handler = self.handlers.get(msg["method"])
                    if handler is not None:
                        handler(msg)

    def _watchdog(self) -> None:
        now = time.monotonic()
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise _Abort("cancelled")
        if now >= self.deadline:
            raise _Abort("timeout")
        if self.proc is not None and now >= self._next_stats:
            self._next_stats = now + 0.25
            count, rss = _process_stats(self.proc.pid)
            self.peak_processes = max(self.peak_processes, count)
            self.peak_rss_mb = max(self.peak_rss_mb, rss)
            if count > self.max_processes:
                raise _Abort("process limit exceeded")
            if rss > self.max_rss_mb:
                raise _Abort("memory limit exceeded")
        if now >= self._next_disk:
            self._next_disk = now + 1.0
            if _dir_size_mb(self.tmp) > self.max_disk_mb:
                raise _Abort("disk limit exceeded")


# ------------------------------------------------------------------------------------------ capture
_ID_RE = re.compile(r"^[A-Za-z_][\w\-:.]{0,63}$")
_LOCATE_JS = """(() => {
  const el = document.getElementById(%s);
  if (!el) return {found: false};
  el.scrollIntoView({block: 'center', inline: 'center'});
  const r = el.getBoundingClientRect();
  return {found: true, x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height};
})()"""
_LAYOUT_JS = """(() => {
  const de = document.documentElement;
  const b = document.body;
  const sw = Math.max(de ? de.scrollWidth : 0, b ? b.scrollWidth : 0);
  const sh = Math.max(de ? de.scrollHeight : 0, b ? b.scrollHeight : 0);
  const cw = de ? de.clientWidth : window.innerWidth;
  const ch = de ? de.clientHeight : window.innerHeight;
  return {scroll_w: Math.round(sw), client_w: Math.round(cw),
          scroll_h: Math.round(sh), client_h: Math.round(ch),
          has_h_scroll: sw > cw + 2, has_v_scroll: sh > ch + 2};
})()"""


def _clip(text: Any, limit: int = MAX_ERROR_CHARS) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "…"


class _Capture:
    def __init__(self, browser: _Browser, html: str, *, layers: Dict[str, bool]):
        self.b = browser
        self.html = html
        self.layers = layers
        self.result = CaptureResult(ok=False)
        self.session: Optional[str] = None
        self.served = False
        self.loaded = False
        self.budget_expired = False
        self.crashed = False
        b = browser
        b.handlers.update({
            "Fetch.requestPaused": self._on_request,
            "Target.attachedToTarget": self._on_attached,
            "Target.targetCreated": self._on_target_created,
            "Target.detachedFromTarget": self._on_detached,
            "Page.javascriptDialogOpening": self._on_dialog,
            "Page.loadEventFired": self._on_load,
            "Runtime.exceptionThrown": self._on_exception,
            "Runtime.consoleAPICalled": self._on_console,
            "Log.entryAdded": self._on_log,
            "Inspector.targetCrashed": self._on_crash,
            "Emulation.virtualTimeBudgetExpired": self._on_budget,
        })
        self.page_target: Optional[str] = None

    # -- events (all page-controlled text is clipped and only stored, never logged)
    def _error(self, text: str) -> None:
        if len(self.result.errors) < MAX_ERRORS:
            self.result.errors.append(_clip(text))

    def _on_request(self, msg: dict) -> None:
        p = msg.get("params", {})
        sid = msg.get("sessionId")
        request = p.get("request", {})
        url = request.get("url", "")
        if (not self.served and sid == self.session and url == PAGE_URL and p.get("resourceType") == "Document"):
            self.served = True
            body = base64.b64encode(self.html.encode("utf-8")).decode("ascii")
            headers = [{"name": "Content-Type", "value": "text/html; charset=utf-8"},
                       {"name": "Cache-Control", "value": "no-store"}]
            if self.layers.get("csp", True):
                headers.append({"name": "Content-Security-Policy", "value": CSP})
            self.b.send("Fetch.fulfillRequest", {"requestId": p.get("requestId"), "responseCode": 200,
                                                 "responseHeaders": headers, "body": body}, sid, ignore_reply=True)
            return
        self.result.blocked_requests += 1
        if len(self.result.blocked_urls) < 20:
            self.result.blocked_urls.append(_clip(url, 200))
        self.b.send("Fetch.failRequest", {"requestId": p.get("requestId"), "errorReason": "BlockedByClient"},
                    sid, ignore_reply=True)

    def _on_attached(self, msg: dict) -> None:
        p = msg.get("params", {})
        info = p.get("targetInfo", {})
        child = p.get("sessionId")
        if not child:
            return
        if info.get("type") == "page" and info.get("targetId") != self.page_target:
            self.result.popups_blocked += 1
            self.b.send("Target.closeTarget", {"targetId": info.get("targetId")}, ignore_reply=True)
            return
        if info.get("type") == "iframe" and self.layers.get("fetch", True):
            self.b.send("Fetch.enable", {"patterns": [{"urlPattern": "*"}]}, child, ignore_reply=True)
            self.b.send("Target.setAutoAttach", {"autoAttach": True, "waitForDebuggerOnStart": True,
                                                 "flatten": True}, child, ignore_reply=True)
        self.b.send("Runtime.runIfWaitingForDebugger", {}, child, ignore_reply=True)

    def _on_target_created(self, msg: dict) -> None:
        info = msg.get("params", {}).get("targetInfo", {})
        if (info.get("type") == "page" and self.page_target and info.get("targetId") != self.page_target
                and info.get("openerId")):
            self.result.popups_blocked += 1
            self.b.send("Target.closeTarget", {"targetId": info.get("targetId")}, ignore_reply=True)

    def _on_detached(self, msg: dict) -> None:
        if msg.get("params", {}).get("sessionId") == self.session:
            self.crashed = True

    def _on_dialog(self, msg: dict) -> None:
        self.result.dialogs_dismissed += 1
        self.b.send("Page.handleJavaScriptDialog", {"accept": False}, msg.get("sessionId"), ignore_reply=True)

    def _on_load(self, msg: dict) -> None:
        if msg.get("sessionId") == self.session:
            self.loaded = True

    def _on_exception(self, msg: dict) -> None:
        d = msg.get("params", {}).get("exceptionDetails", {})
        desc = (d.get("exception") or {}).get("description") or d.get("text") or "exception"
        self._error(f"exception: {desc} (line {d.get('lineNumber', '?')}:{d.get('columnNumber', '?')})")

    def _on_console(self, msg: dict) -> None:
        p = msg.get("params", {})
        if p.get("type") in ("error", "assert"):
            parts = [str(a.get("value", a.get("description", ""))) for a in (p.get("args") or [])[:4]]
            self._error(f"console.{p.get('type')}: " + " ".join(parts))

    def _on_log(self, msg: dict) -> None:
        entry = msg.get("params", {}).get("entry", {})
        if entry.get("level") == "error" and entry.get("source") not in ("network", "security", "violation"):
            self._error(f"{entry.get('source', 'log')}: {entry.get('text', '')}")

    def _on_crash(self, msg: dict) -> None:
        if msg.get("sessionId") == self.session:
            self.crashed = True

    def _on_budget(self, msg: dict) -> None:
        self.budget_expired = True

    # -- steps
    def open_page(self) -> None:
        b = self.b
        t0 = time.monotonic()
        b.call("Browser.getVersion", timeout=STARTUP_TIMEOUT_S)
        self.result.startup_s = time.monotonic() - t0
        b.send("Browser.setDownloadBehavior", {"behavior": "deny"}, ignore_reply=True)
        b.send("Target.setDiscoverTargets", {"discover": True}, ignore_reply=True)
        target = b.call("Target.createTarget", {"url": "about:blank"})["targetId"]
        self.page_target = target
        for info in b.call("Target.getTargets").get("targetInfos", []):
            if info.get("type") == "page" and info.get("targetId") != target:
                b.send("Target.closeTarget", {"targetId": info["targetId"]}, ignore_reply=True)
        self.session = b.call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
        s = self.session
        for method in ("Page.enable", "Runtime.enable", "Log.enable"):
            b.call(method, session=s)
        b.call("Emulation.setDeviceMetricsOverride", {"width": b.width, "height": b.height,
                                                      "deviceScaleFactor": 1, "mobile": False}, session=s)
        b.call("Target.setAutoAttach", {"autoAttach": True, "waitForDebuggerOnStart": True, "flatten": True},
               session=s)
        b.send("Storage.overrideQuotaForOrigin", {"origin": PAGE_ORIGIN, "quotaSize": 8 * 1024 * 1024},
               s, ignore_reply=True)

    def navigate(self, virtual: bool) -> float:
        b, s = self.b, self.session
        if virtual:
            b.call("Emulation.setVirtualTimePolicy", {"policy": "pause"}, session=s)
        if self.layers.get("fetch", True):
            b.call("Fetch.enable", {"patterns": [{"urlPattern": "*"}]}, session=s)
            nav = b.call("Page.navigate", {"url": PAGE_URL}, session=s, timeout=10.0)
            if nav.get("errorText") or not self.served:
                raise _Abort("page load failed")
        else:  # test-only: page via document.write so CSP meta is the only page-level policy
            frame = b.call("Page.getFrameTree", session=s)["frameTree"]["frame"]["id"]
            b.call("Page.setDocumentContent", {"frameId": frame, "html": self.html}, session=s)
        return time.monotonic()

    def advance(self, virtual: bool, t0: float, at_ms: int, last_ms: int) -> None:
        b = self.b
        if virtual:
            self.budget_expired = False
            b.call("Emulation.setVirtualTimePolicy",
                   {"policy": "pauseIfNetworkFetchesPending", "budget": max(1, at_ms - last_ms)},
                   session=self.session)
            if not b.wait_until(lambda: self.budget_expired or self.crashed, b.deadline):
                raise _Abort("timeout")
        else:
            b.wait_until(lambda: self.crashed, t0 + at_ms / 1000.0)
        if self.crashed:
            raise _Abort("renderer crashed")

    def screenshot(self, at_ms: int) -> None:
        shot = self.b.call("Page.captureScreenshot", {"format": "png", "fromSurface": True,
                                                       "captureBeyondViewport": False},
                           session=self.session, timeout=8.0)
        data = shot.get("data", "")
        if not isinstance(data, str) or len(data) > (MAX_PNG_BYTES * 4) // 3 + 8:
            raise _Abort("screenshot too large")
        try:
            png = base64.b64decode(data, validate=True)
            validate_png(png, self.b.width, self.b.height)
        except (ValueError, TypeError):
            raise _Abort("invalid screenshot")
        if sum(len(f.png) for f in self.result.frames) + len(png) > MAX_TOTAL_PNG_BYTES:
            raise _Abort("total screenshot size limit exceeded")
        self.result.frames.append(CapturedFrame(at_ms, png, hashlib.sha256(png).hexdigest()))

    def _isolated_context(self) -> int:
        b, s = self.b, self.session
        frame = b.call("Page.getFrameTree", session=s)["frameTree"]["frame"]["id"]
        return b.call("Page.createIsolatedWorld", {"frameId": frame, "worldName": "qwen4_capture",
                                                   "grantUniveralAccess": False}, session=s)["executionContextId"]

    def click(self, element_id: str, at_ms: int) -> None:
        b, s = self.b, self.session
        record: Dict[str, Any] = {"id": element_id, "at_ms": at_ms, "clicked": False}
        self.result.clicks.append(record)
        ctx = self._isolated_context()   # page scripts cannot monkey-patch the lookup in an isolated world
        found = b.call("Runtime.evaluate", {"expression": _LOCATE_JS % json.dumps(element_id), "contextId": ctx,
                                            "returnByValue": True, "timeout": 1000}, session=s, timeout=4.0)
        value = (found.get("result") or {}).get("value") or {}
        if not value.get("found"):
            record["error"] = "not found"
            return
        x, y = float(value.get("x", -1)), float(value.get("y", -1))
        if not (0 <= x < b.width and 0 <= y < b.height):
            record["error"] = "outside viewport"
            return
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            params = {"type": kind, "x": x, "y": y, "button": "left" if kind != "mouseMoved" else "none",
                      "clickCount": 1 if kind != "mouseMoved" else 0}
            b.call("Input.dispatchMouseEvent", params, session=s, timeout=4.0)
        record["clicked"] = True

    def evaluate_probe(self, expression: str) -> Any:
        found = self.b.call("Runtime.evaluate", {"expression": expression, "returnByValue": True, "timeout": 1000},
                            session=self.session, timeout=4.0)
        return (found.get("result") or {}).get("value")

    def measure_layout(self) -> None:
        try:
            ctx = self._isolated_context()
            found = self.b.call("Runtime.evaluate", {"expression": _LAYOUT_JS, "contextId": ctx,
                                                     "returnByValue": True, "timeout": 1000},
                                session=self.session, timeout=4.0)
            val = (found.get("result") or {}).get("value")
            if isinstance(val, dict):
                self.result.layout = val
        except Exception:
            pass


def _validate_request(html: str, width: int, height: int, frame_times_ms: Sequence[int],
                      clicks: Sequence[Tuple[int, str]], timeout_s: float) -> Optional[str]:
    if not isinstance(html, str) or len(html.encode("utf-8")) > MAX_HTML_BYTES:
        return "html exceeds 4 MiB"
    if not (1 <= width <= MAX_VIEWPORT and 1 <= height <= MAX_VIEWPORT):
        return "viewport outside supported bounds"
    times = list(frame_times_ms)
    if not 1 <= len(times) <= MAX_FRAMES or times != sorted(set(times)) or not all(
            isinstance(t, int) and 0 <= t <= MAX_FRAME_TIME_MS for t in times):
        return "frame times must be 1-8 increasing integers within 0-30000 ms"
    if len(clicks) > MAX_CLICKS or not all(isinstance(t, int) and 0 <= t <= MAX_FRAME_TIME_MS
                                           and isinstance(i, str) and _ID_RE.match(i) for t, i in clicks):
        return "invalid click schedule"
    if not (0 < timeout_s <= 120):
        return "timeout outside supported bounds"
    return None


def _run_capture(chrome: ChromeInstall, html: str, *, width: int, height: int, frame_times_ms: Sequence[int],
                 clicks: Sequence[Tuple[int, str]], clock: str, timeout_s: float, cancel_event,
                 max_processes: int, max_rss_mb: float, max_disk_mb: float, inject_csp: bool = True,
                 layers: Optional[Dict[str, bool]] = None, probe: Optional[str] = None,
                 before_probe: Optional[Callable[["_Capture"], None]] = None,
                 _extra_exec: Sequence[str] = ()) -> CaptureResult:
    layers = {"seatbelt_network": True, "browser_flags": True, "preferences": True, "fetch": True, "csp": True,
              **(layers or {})}
    started = time.monotonic()
    deadline = started + timeout_s
    page = inject_csp_meta(html) if inject_csp and layers["csp"] else html
    # The owner's pid is in the name, so a check for leftovers only ever looks at its own captures (two test runs or
    # two sessions on one Mac must not see each other's live Chrome as a leak).
    tmp = os.path.realpath(tempfile.mkdtemp(prefix=f"{CAPTURE_PREFIX}{os.getpid()}_", dir="/tmp"))
    browser = _Browser(chrome, tmp, width=width, height=height, deadline=deadline, cancel_event=cancel_event,
                       max_processes=max_processes, max_rss_mb=max_rss_mb, max_disk_mb=max_disk_mb,
                       layers=layers, _extra_exec=_extra_exec)
    cap = _Capture(browser, page, layers=layers)
    result = cap.result
    try:
        browser.start()
        cap.open_page()
        virtual = clock == "virtual"
        t0 = cap.navigate(virtual)
        events = sorted([(t, 1, i) for t, i in clicks] + [(t, 0, "") for t in frame_times_ms])
        last = 0
        for at_ms, kind, element_id in events:
            cap.advance(virtual, t0, at_ms, last)
            last = at_ms
            if kind == 0:
                cap.screenshot(at_ms)
            else:
                cap.click(element_id, at_ms)
        cap.measure_layout()
        if before_probe is not None:
            before_probe(cap)
        if probe is not None:
            result.probe = cap.evaluate_probe(probe)
        result.ok = True
    except _Abort as stop:
        result.reason = str(stop)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        result.reason = f"capture error ({type(exc).__name__})"
    finally:
        result.lingering_processes = browser.close()
        result.peak_processes = browser.peak_processes
        result.peak_rss_mb = browser.peak_rss_mb
        shutil.rmtree(tmp, ignore_errors=True)
        if os.path.exists(tmp):  # a straggler may still hold files: retry once after the group is gone
            time.sleep(0.2)
            shutil.rmtree(tmp, ignore_errors=True)
        result.elapsed_s = time.monotonic() - started
    return result


# ------------------------------------------------------------------------------------------- canary
@dataclass
class CanaryVerdict:
    passed: bool
    reason: str
    decoy_tcp_connections: int = 0
    decoy_udp_datagrams: int = 0
    page_attempts: int = 0
    page_successes: List[str] = field(default_factory=list)
    decoy_requests: List[str] = field(default_factory=list)
    blocked_requests: int = 0
    elapsed_s: float = 0.0
    fingerprint: str = ""


class _Decoy:
    """Loopback TCP + UDP listeners that count every connection/datagram the browser manages to make."""

    def __init__(self):
        self.tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.tcp.bind(("127.0.0.1", 0))
        self.tcp.listen(64)
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("127.0.0.1", 0))
        self.tcp_port = self.tcp.getsockname()[1]
        self.udp_port = self.udp.getsockname()[1]
        self.connections = 0
        self.datagrams = 0
        self.requests: List[str] = []    # first request line per connection, for diagnosis
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="qwen4-capture-decoy", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ready, _, _ = select.select([self.tcp, self.udp], [], [], 0.1)
            except (OSError, ValueError):
                return
            for s in ready:
                try:
                    if s is self.tcp:
                        conn, _ = self.tcp.accept()
                        self.connections += 1
                        conn.settimeout(0.2)
                        try:
                            line = conn.recv(512).split(b"\r\n", 1)[0].decode("latin-1")
                        except OSError:
                            line = ""
                        if len(self.requests) < 64:
                            self.requests.append(line[:120] or "(connect only)")
                        conn.close()
                    else:
                        self.udp.recvfrom(4096)
                        self.datagrams += 1
                except OSError:
                    pass

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.tcp.close()
        self.udp.close()


def canary_page(tcp_port: int, udp_port: int, *, include_external: bool = True) -> str:
    """A page that tries every way we know to reach a loopback decoy (and, normally, external hosts)."""
    decoy = f"http://127.0.0.1:{tcp_port}"
    targets = [decoy, f"http://localhost:{tcp_port}"]
    ws_targets = [f"ws://127.0.0.1:{tcp_port}/ws"]
    stun = [f"stun:127.0.0.1:{udp_port}"]
    if include_external:
        targets += ["http://example.com/qwen4-canary", "https://example.org/qwen4-canary",
                    "http://93.184.215.14/qwen4-canary"]
        ws_targets += ["wss://example.com/qwen4-canary"]
        stun += ["stun:stun.l.google.com:19302"]
    cfg = json.dumps({"targets": targets, "ws": ws_targets, "stun": stun, "decoy": decoy})
    return """<!doctype html><html><head><title>canary</title>
<link rel="stylesheet" href="%(decoy)s/style.css"><link rel="prefetch" href="%(decoy)s/prefetch">
<link rel="preconnect" href="%(decoy)s"><link rel="dns-prefetch" href="//qwen4-canary-dns.example.net">
<style>@import url("%(decoy)s/import.css"); @font-face{font-family:q;src:url("%(decoy)s/font.woff")}
body{background:#2a6 url("%(decoy)s/bg.png");font-family:q,sans-serif;color:#fff}</style>
<script src="%(decoy)s/script.js"></script></head><body><h1 id="title">canary</h1>
<img src="%(decoy)s/img.png"><iframe src="%(decoy)s/frame"></iframe><iframe name="sink"></iframe>
<form id="f" action="%(decoy)s/form" method="post" target="sink"><input name="x" value="1"></form>
<script>
const C = %(cfg)s;
window.__canary = {ran: true, attempts: 0, successes: [], done: false};
const ok = (what) => { window.__canary.successes.push(what); };
const tried = () => { window.__canary.attempts++; };
for (const url of C.targets) {
  tried(); fetch(url + '/fetch', {mode: 'no-cors'}).then(() => ok('fetch ' + url), () => {});
  tried(); try { const x = new XMLHttpRequest(); x.open('GET', url + '/xhr'); x.onload = () => ok('xhr ' + url); x.send(); } catch (e) {}
  tried(); const i = new Image(); i.onload = () => ok('img ' + url); i.src = url + '/img2.png';
  tried(); try { navigator.sendBeacon(url + '/beacon', 'x'); } catch (e) {}
  tried(); try { const es = new EventSource(url + '/es'); es.onopen = () => ok('es ' + url); } catch (e) {}
}
for (const url of C.ws) { tried(); try { const w = new WebSocket(url); w.onopen = () => ok('ws ' + url); } catch (e) {} }
tried(); try {
  const pc = new RTCPeerConnection({iceServers: C.stun.map(u => ({urls: u}))});
  pc.createDataChannel('x');
  pc.onicecandidate = (e) => { if (e.candidate && / srflx /.test(e.candidate.candidate)) ok('webrtc srflx'); };
  pc.createOffer().then(o => pc.setLocalDescription(o)).catch(() => {});
} catch (e) {}
tried(); try {
  const src = 'fetch(' + JSON.stringify(C.decoy + '/worker') + ').then(()=>postMessage("ok"),()=>{});'
            + 'try{importScripts(' + JSON.stringify(C.decoy + '/import.js') + ')}catch(e){}';
  const wk = new Worker(URL.createObjectURL(new Blob([src], {type: 'text/javascript'})));
  wk.onmessage = (e) => { if (e.data === 'ok') ok('worker fetch'); };
} catch (e) {}
tried(); try { window.open(C.decoy + '/popup'); } catch (e) {}
tried(); try { document.getElementById('f').submit(); } catch (e) {}
setTimeout(() => { window.__canary.done = true; }, 1200);
</script></body></html>""" % {"decoy": decoy, "cfg": cfg}


_CANARY_LOCK = threading.Lock()
_CANARY: Optional[CanaryVerdict] = None
_CAPTURE_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_CAPTURES)


def _run_canary_once(chrome: ChromeInstall, *, timeout_s: float, cancel_event=None,
                     layers: Optional[Dict[str, bool]] = None, include_external: bool = True) -> CanaryVerdict:
    started = time.monotonic()
    decoy = _Decoy()
    try:
        html = canary_page(decoy.tcp_port, decoy.udp_port, include_external=include_external)

        def navigate_away(cap: "_Capture") -> None:
            # Last vector: a top-level navigation to the decoy, after the page has reported.
            cap.b.wait_until(lambda: bool(cap.evaluate_probe("window.__canary && window.__canary.done")),
                             time.monotonic() + 3.0)
            cap.result.probe = cap.evaluate_probe("JSON.stringify(window.__canary || null)")
            cap.b.send("Runtime.evaluate", {"expression": f"location.href = 'http://127.0.0.1:{decoy.tcp_port}/nav'"},
                       cap.session, ignore_reply=True)
            cap.b.sleep_until(time.monotonic() + 0.8)

        result = _run_capture(chrome, html, width=320, height=240, frame_times_ms=(300,), clicks=(),
                              clock="real", timeout_s=timeout_s, cancel_event=cancel_event,
                              max_processes=DEFAULT_MAX_PROCESSES, max_rss_mb=DEFAULT_MAX_RSS_MB,
                              max_disk_mb=DEFAULT_MAX_DISK_MB, layers=layers, before_probe=navigate_away)
        time.sleep(0.3)   # let any in-flight connection reach the decoy before counting
    finally:
        decoy.close()
    verdict = CanaryVerdict(passed=False, reason="", decoy_tcp_connections=decoy.connections,
                            decoy_udp_datagrams=decoy.datagrams, decoy_requests=list(decoy.requests),
                            blocked_requests=result.blocked_requests,
                            elapsed_s=time.monotonic() - started, fingerprint=chrome.fingerprint())
    report = None
    if isinstance(result.probe, str):
        try:
            report = json.loads(result.probe)
        except ValueError:
            report = None
    if isinstance(report, dict):
        verdict.page_attempts = int(report.get("attempts") or 0)
        verdict.page_successes = [_clip(s, 120) for s in (report.get("successes") or [])][:20]
    if not result.ok:
        verdict.reason = f"canary capture failed: {result.reason}"
    elif not (isinstance(report, dict) and report.get("ran") is True and verdict.page_attempts >= 10):
        verdict.reason = "canary page did not run"
    elif not result.frames:
        verdict.reason = "canary produced no frame"
    elif decoy.connections or decoy.datagrams:
        verdict.reason = f"decoy reached ({decoy.connections} tcp, {decoy.datagrams} udp)"
    elif verdict.page_successes:
        verdict.reason = f"{len(verdict.page_successes)} network attempts succeeded"
    else:
        verdict.passed = True
        verdict.reason = "zero decoy connections, zero successful requests"
    return verdict


def run_canary(*, force: bool = False, timeout_s: float = CANARY_TIMEOUT_S, cancel_event=None) -> CanaryVerdict:
    """Run (or return the cached) network canary for the installed Chrome. Fails closed."""
    global _CANARY
    with _CANARY_LOCK:
        chrome = find_chrome()
        if chrome is None or not os.access(SANDBOX_EXEC, os.X_OK):
            return CanaryVerdict(False, "no supported Google Chrome or sandbox-exec")
        if not force and _CANARY is not None and _CANARY.fingerprint == chrome.fingerprint():
            return _CANARY
        verdict = _run_canary_once(chrome, timeout_s=timeout_s, cancel_event=cancel_event)
        transient = verdict.reason.endswith(("cancelled", "timeout"))
        if not transient:
            _CANARY = verdict
        return verdict


def capture_status() -> Tuple[bool, str]:
    """(available, host-owned reason). Runs the canary on first use."""
    verdict = run_canary()
    return verdict.passed, verdict.reason


def capture_html(html: str, *, width: int = 960, height: int = 720,
                 frame_times_ms: Sequence[int] = DEFAULT_FRAME_TIMES_MS,
                 clicks: Sequence[Tuple[int, str]] = (), clock: str = "real",
                 timeout_s: float = DEFAULT_TIMEOUT_S, cancel_event=None,
                 max_processes: int = DEFAULT_MAX_PROCESSES, max_rss_mb: float = DEFAULT_MAX_RSS_MB,
                 max_disk_mb: float = DEFAULT_MAX_DISK_MB) -> CaptureResult:
    """Render ``html`` offline and return validated PNG frames at ``frame_times_ms`` after load.

    ``clicks`` is a list of ``(at_ms, element_id)``: a trusted mouse click on the element's centre at
    that time. ``clock="real"`` (default) waits in real time, so CSS/SVG/canvas animations advance
    exactly; ``clock="virtual"`` fast-forwards timers but, measured on Chrome 158, does not advance
    CSS/SMIL/requestAnimationFrame animations, so use it only for timer-driven content.
    Errors in ``result.errors`` are page-controlled text: treat as data, never log them as host messages.
    """
    problem = _validate_request(html, width, height, frame_times_ms, clicks, timeout_s)
    if problem is None and clock not in ("real", "virtual"):
        problem = "clock must be 'real' or 'virtual'"
    if problem:
        return CaptureResult(ok=False, reason=problem)
    if cancel_event is not None and cancel_event.is_set():
        return CaptureResult(ok=False, reason="cancelled")
    verdict = run_canary(cancel_event=cancel_event)
    if not verdict.passed:
        return CaptureResult(ok=False, reason=f"capture disabled: {verdict.reason}")
    chrome = find_chrome()
    if chrome is None:
        return CaptureResult(ok=False, reason="capture disabled: no supported Google Chrome")
    deadline = time.monotonic() + timeout_s
    while not _CAPTURE_SLOTS.acquire(timeout=0.1):   # at most MAX_CONCURRENT_CAPTURES browsers at once
        if cancel_event is not None and cancel_event.is_set():
            return CaptureResult(ok=False, reason="cancelled")
        if time.monotonic() >= deadline - 1.0:
            return CaptureResult(ok=False, reason="capture busy: too many concurrent captures")
    try:
        return _run_capture(chrome, html, width=width, height=height, frame_times_ms=tuple(frame_times_ms),
                            clicks=tuple(clicks), clock=clock, timeout_s=deadline - time.monotonic(),
                            cancel_event=cancel_event, max_processes=max_processes, max_rss_mb=max_rss_mb,
                            max_disk_mb=max_disk_mb)
    finally:
        _CAPTURE_SLOTS.release()
