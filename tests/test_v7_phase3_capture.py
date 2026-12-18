"""Phase 3-1: offline, sandboxed multi-frame webpage capture (Seatbelt allow-list, DevTools pipe, canary).

Pure tests always run. Live tests need Google Chrome in /Applications and sandbox-exec; they never touch
the network (the canary's decoy listens on 127.0.0.1 only) and never use the user's Chrome profile.
"""
import base64
import hashlib
import json
import os
import secrets
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.verifiers import browser_capture as bc  # noqa: E402
from src.verifiers import sandbox, svg_runtime  # noqa: E402

CHROME = bc.find_chrome()
LIVE = CHROME is not None and os.access(bc.SANDBOX_EXEC, os.X_OK)
FAKE_CHROME = bc.ChromeInstall(
    Path("/Applications/Google Chrome.app"), Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    Path("/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Versions/1"),
    (Path("/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Versions/1"
          "/Helpers/Google Chrome Helper.app/Contents/MacOS/Google Chrome Helper"),),
    (Path("/Applications/Google Chrome.app/Contents/Frameworks/Google Chrome Framework.framework/Versions/1"
          "/Helpers/chrome_crashpad_handler"), Path("/usr/bin/profiles")))


def make_png(width, height, rgb=(255, 0, 0)):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + bytes(rgb) * width) * height
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def decode_png(data):
    """Minimal 8-bit RGB/RGBA PNG decoder (non-interlaced) -> (w, h, rows of (r,g,b) tuples)."""
    pos, idat = 8, b""
    while pos < len(data):
        length = int.from_bytes(data[pos:pos + 4], "big")
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            w, h, depth, color = struct.unpack(">IIBB", body[:10])
            assert depth == 8 and color in (2, 6) and body[12] == 0
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    raw, bpp = zlib.decompress(idat), (3 if color == 2 else 4)
    stride, prev, rows, i = w * bpp, bytearray(w * bpp), [], 0
    for _ in range(h):
        kind, line = raw[i], bytearray(raw[i + 1:i + 1 + stride])
        i += 1 + stride
        for x in range(stride):
            a = line[x - bpp] if x >= bpp else 0
            b, c = prev[x], (prev[x - bpp] if x >= bpp else 0)
            if kind == 1:
                line[x] = (line[x] + a) & 255
            elif kind == 2:
                line[x] = (line[x] + b) & 255
            elif kind == 3:
                line[x] = (line[x] + ((a + b) >> 1)) & 255
            elif kind == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append([tuple(line[k:k + 3]) for k in range(0, stride, bpp)])
        prev = line
    return w, h, rows


def centroid_x(png, match):
    _, _, rows = decode_png(png)
    xs = [x for row in rows for x, px in enumerate(row) if match(px)]
    return sum(xs) / len(xs) if xs else None


def capture_processes():
    out = subprocess.run(["/bin/ps", "-A", "-o", "pid=,command="], capture_output=True, text=True).stdout
    mine = f"{bc.CAPTURE_PREFIX}{os.getpid()}_"  # only this test process's captures, not a parallel run's
    return [line for line in out.splitlines() if mine in line and "/bin/ps" not in line]


# ============================================================================== pure policy tests
class PolicyTests(unittest.TestCase):
    def test_allow_list_is_minimal_and_every_entry_explained(self):
        self.assertEqual(sorted(bc.MACH_ALLOW), ["com.apple.coreservices.launchservicesd",
                                                 "com.apple.windowserver.active"])
        for table in (bc.MACH_ALLOW, bc.MACH_BLOCK, bc.MACH_BLOCK_PREFIXES):
            for name, reason in table.items():
                self.assertRegex(name, r"^[\w.@-]+$")
                self.assertGreater(len(reason.strip()), 15, name)

    def test_allow_list_never_contains_block_listed_services(self):
        for name in bc.MACH_ALLOW:
            self.assertFalse(bc.mach_name_blocked(name), name)
        self.assertFalse(bc.mach_name_blocked(bc._RENDEZVOUS + "123"))
        for must_block in ("com.apple.nsurlsessiond", "com.apple.mDNSResponder", "com.apple.dnssd.service",
                           "com.apple.trustd", "com.apple.trustd.agent", "com.apple.networkd",
                           "com.apple.cfnetwork.cfnetworkagent", "com.apple.lsd.mapdb",
                           "com.apple.coreservices.appleevents", "com.apple.SecurityServer",
                           "com.google.Keystone.Agent", "com.google.GoogleUpdater.wake"):
            self.assertTrue(bc.mach_name_blocked(must_block), must_block)
        for name in list(bc.MACH_BLOCK) + ["com.google.Keystone.Daemon"]:
            with self.assertRaisesRegex(ValueError, "block-listed"):
                bc.build_browser_profile("/private/tmp/qwen4_capture_x", FAKE_CHROME,
                                         mach_allow={**bc.MACH_ALLOW, name: "tempting"})

    def test_profile_denies_network_users_and_unlisted_services(self):
        profile = bc.build_browser_profile("/private/tmp/qwen4_capture_x", FAKE_CHROME)
        lines = [line.strip() for line in profile.splitlines()]
        for needle in ("(deny default)", "(deny network*)", "(deny mach-lookup)", "(deny lsopen)",
                       "(deny appleevent-send)", '(deny file-read* file-write* (subpath "/Users"))'):
            self.assertIn(needle, lines)
        # Order matters in SBPL (last match wins): deny-all, then the allow-list, then the block-list.
        deny_all, allow, block = (lines.index("(deny mach-lookup)"), lines.index("(allow mach-lookup"),
                                  lines.index("(deny mach-lookup"))
        self.assertLess(deny_all, allow)
        self.assertLess(allow, block)
        self.assertGreater(lines.index('(allow network-bind (subpath "/private/tmp/qwen4_capture_x"))'),
                           lines.index("(deny network*)"))
        allowed = profile[profile.index("(allow mach-lookup"):profile.index("(allow mach-register")]
        self.assertEqual(sorted(set(__import__("re").findall(r'global-name "([^"]+)"', allowed))),
                         sorted(bc.MACH_ALLOW))
        self.assertIn('(param "BROWSER_PID")', allowed)
        self.assertNotIn("global-name-prefix", allowed)
        for forbidden in ("network-outbound", "network-inbound", "(allow default", "/bin/sh",
                          "(allow file-write* (subpath \"/Users"):
            self.assertNotIn(forbidden, profile)
        execs = profile[profile.index("(allow process-exec"):profile.index("(allow process-info")]
        for forbidden in ("GoogleUpdater", "Alerts", "app_mode_loader", "subpath", "/bin/sh", "/usr/bin/python"):
            self.assertNotIn(forbidden, execs)
        # 3-7 (approved 2026-12-08): crashpad and the MDM probe may start, so Chrome children stop crashing and
        # macOS stops showing "quit unexpectedly" - but only these two, each by exact path, inside this profile.
        self.assertIn('(literal "/usr/bin/profiles")', execs)
        self.assertIn('/Helpers/chrome_crashpad_handler")', execs)
        self.assertEqual(len(__import__("re").findall(r"/usr/bin/", execs)), 1)
        reads = profile[profile.index("(allow file-read*"):profile.index("(allow file-write*")]
        self.assertIn('(literal "/usr/bin/profiles")', reads)
        self.assertNotIn('(subpath "/usr/bin', reads)
        if CHROME is not None:
            self.assertEqual({p.name for p in CHROME.quiet_exec} - {"chrome_crashpad_handler", "profiles"}, set())
        self.assertIn("(remote ip \"localhost:*\")",
                      bc.build_browser_profile("/private/tmp/qwen4_capture_x", FAKE_CHROME, _loopback_network=True))
        with self.assertRaises(ValueError):
            bc.build_browser_profile("/Users/someone/tmp", FAKE_CHROME)
        with self.assertRaises(ValueError):
            bc.build_browser_profile('/private/tmp/qwen4_"x', FAKE_CHROME)

    def test_browser_flags_cut_every_network_path(self):
        flags = bc._chrome_flags("/private/tmp/qwen4_capture_x", 320, 240, 40123)
        for flag in ("--headless", "--no-sandbox", "--remote-debugging-pipe", "--host-resolver-rules=MAP * ~NOTFOUND",
                     "--proxy-server=http://127.0.0.1:40123", "--proxy-bypass-list=<-loopback>",
                     "--disable-background-networking", "--disable-component-update", "--disable-sync",
                     "--disable-breakpad", "--use-mock-keychain", "--no-first-run",
                     "--user-data-dir=/private/tmp/qwen4_capture_x/profile"):
            self.assertIn(flag, flags)
        self.assertFalse(any(f.startswith("--remote-debugging-port") for f in flags))

    def test_python_and_node_profiles_are_byte_identical(self):
        # This module must not change the shared Python/Node sandbox; pin its exact output.
        expected = {
            "{}": "502671d6d3ef782f03043a1096b56a6fea26078894873cd226e38a69af52f523",
            "libs": "60e05cd9b7864cfba98e510b81203620984644b088dd1459935e9705da529930",
            "node": "2cb3a6a90c34d580b6c27465b66a12ce6599eecfd3801460d22f2061a705249e",
        }
        cases = {"{}": {}, "libs": {"extra_read_dirs": ["/private/tmp/qwen4_pin_libs"]},
                 "node": {"node_executable": "/opt/homebrew/bin/node"}}
        for key, kwargs in cases.items():
            text = sandbox.build_deny_default_profile("/private/tmp/qwen4_pin", **kwargs)
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), expected[key], key)


class PageLayerTests(unittest.TestCase):
    def test_csp_meta_is_injected_first_in_head(self):
        meta = f'<meta http-equiv="Content-Security-Policy" content="{bc.CSP}">'
        self.assertIn("<head lang=x>" + meta + "<title>", bc.inject_csp_meta("<html><head lang=x><title>t</title>"))
        self.assertIn("<html><head>" + meta + "</head><body>", bc.inject_csp_meta("<html><body>x</body></html>"))
        self.assertTrue(bc.inject_csp_meta("<!DOCTYPE html><p>x").startswith("<!DOCTYPE html><head>" + meta))
        self.assertTrue(bc.inject_csp_meta("<p>x").startswith("<head>" + meta))

    def test_csp_only_allows_inline_and_local_schemes(self):
        self.assertIn("default-src 'none'", bc.CSP)
        sources = " ".join(part.split(" ", 1)[1] for part in bc.CSP.split("; ") if " " in part)
        for token in sources.split():
            self.assertIn(token, {"'none'", "'unsafe-inline'", "'unsafe-eval'", "'wasm-unsafe-eval'", "data:", "blob:"})
        for directive in ("connect-src", "form-action 'none'", "base-uri 'none'", "object-src 'none'"):
            self.assertIn(directive, bc.CSP)


class _StubBrowser:
    width, height = 100, 100

    def __init__(self):
        self.handlers, self.sent = {}, []

    def send(self, method, params=None, session=None, ignore_reply=False):
        self.sent.append((method, params or {}, session))
        return len(self.sent)


class InterceptionTests(unittest.TestCase):
    def test_main_document_is_served_once_with_csp_and_everything_else_is_failed(self):
        browser = _StubBrowser()
        cap = bc._Capture(browser, "<p>page</p>", layers={})
        cap.session = "S"

        def paused(url, kind="Document", session="S", rid="r"):
            browser.handlers["Fetch.requestPaused"]({"sessionId": session, "params": {
                "requestId": rid, "resourceType": kind, "request": {"url": url}}})

        paused(bc.PAGE_URL)
        method, params, session = browser.sent[-1]
        self.assertEqual((method, session, params["responseCode"]), ("Fetch.fulfillRequest", "S", 200))
        headers = {h["name"]: h["value"] for h in params["responseHeaders"]}
        self.assertEqual(headers["Content-Security-Policy"], bc.CSP)
        self.assertEqual(base64.b64decode(params["body"]).decode(), "<p>page</p>")
        for url, kind, session in ((bc.PAGE_URL, "Document", "S"), (bc.PAGE_URL + "?x", "Document", "S"),
                                   ("http://127.0.0.1:9/", "XHR", "S"), ("https://example.com/", "Document", "child"),
                                   ("file:///etc/hosts", "Image", "S")):
            paused(url, kind, session, rid=url)
            method, params, _ = browser.sent[-1]
            self.assertEqual((method, params["errorReason"]), ("Fetch.failRequest", "BlockedByClient"), url)
        self.assertEqual(cap.result.blocked_requests, 5)

    def test_popups_are_closed_and_dialogs_dismissed(self):
        browser = _StubBrowser()
        cap = bc._Capture(browser, "<p>x</p>", layers={})
        cap.session, cap.page_target = "S", "T"
        browser.handlers["Target.attachedToTarget"]({"params": {"sessionId": "P", "targetInfo": {
            "type": "page", "targetId": "POPUP"}}})
        browser.handlers["Page.javascriptDialogOpening"]({"sessionId": "S", "params": {"type": "alert"}})
        self.assertIn(("Target.closeTarget", {"targetId": "POPUP"}, None), browser.sent)
        self.assertIn(("Page.handleJavaScriptDialog", {"accept": False}, "S"), browser.sent)
        self.assertEqual((cap.result.popups_blocked, cap.result.dialogs_dismissed), (1, 1))


class PngTests(unittest.TestCase):
    def test_valid_png_and_dimensions(self):
        self.assertEqual(bc.validate_png(make_png(3, 2), 3, 2), (3, 2))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            bc.validate_png(make_png(3, 2), 2, 3)

    def test_rejects_corrupt_or_oversized_png(self):
        good = make_png(4, 4)
        bad_crc = bytearray(good)
        bad_crc[40] ^= 0xFF
        for data in (b"", good[:-1], good + b"x", b"GIF89a" + good[6:], bytes(bad_crc), good[:33] + good[-12:]):
            with self.assertRaises(ValueError):
                bc.validate_png(data, 4, 4)
        with self.assertRaisesRegex(ValueError, "size"):
            bc.validate_png(good, 4, 4, max_bytes=len(good) - 1)


class RequestValidationTests(unittest.TestCase):
    def test_bad_requests_are_refused_before_any_launch(self):
        with patch.object(bc, "run_canary") as canary, patch.object(bc, "_run_capture") as run:
            for kwargs in ({"html": "x" * (bc.MAX_HTML_BYTES + 1)}, {"width": 0}, {"height": 1601},
                           {"frame_times_ms": ()}, {"frame_times_ms": (500, 100)}, {"frame_times_ms": (1, 1)},
                           {"frame_times_ms": (40_000,)}, {"frame_times_ms": tuple(range(9))},
                           {"clicks": ((10, "bad id"),)}, {"clicks": ((10, "x"),) * 9}, {"timeout_s": 0},
                           {"clock": "warp"}):
                args = {"html": "<p>x</p>", **kwargs}
                result = bc.capture_html(**args)
                self.assertFalse(result.ok, kwargs)
                self.assertTrue(result.reason, kwargs)
            canary.assert_not_called()
            run.assert_not_called()


class _FakeChrome:
    def fingerprint(self):
        return "fake-fp"


class FailClosedTests(unittest.TestCase):
    def setUp(self):
        self._saved = bc._CANARY
        bc._CANARY = None

    def tearDown(self):
        bc._CANARY = self._saved

    def test_missing_chrome_disables_capture(self):
        with patch.object(bc, "find_chrome", return_value=None), patch.object(bc, "_run_capture") as run:
            verdict = bc.run_canary(force=True)
            self.assertFalse(verdict.passed)
            result = bc.capture_html("<p>x</p>")
        self.assertFalse(result.ok)
        self.assertIn("capture disabled", result.reason)
        run.assert_not_called()

    def test_failed_canary_blocks_capture_and_is_cached(self):
        bad = bc.CanaryVerdict(False, "decoy reached (1 tcp, 0 udp)", decoy_tcp_connections=1, fingerprint="fake-fp")
        with patch.object(bc, "find_chrome", return_value=_FakeChrome()), \
             patch.object(bc.os, "access", return_value=True), \
             patch.object(bc, "_run_canary_once", return_value=bad) as once, \
             patch.object(bc, "_run_capture") as run:
            for _ in range(3):
                result = bc.capture_html("<p>x</p>")
                self.assertFalse(result.ok)
                self.assertIn("decoy reached", result.reason)
        self.assertEqual(once.call_count, 1)
        run.assert_not_called()

    def test_at_most_two_browsers_capture_at_once(self):
        import threading
        live, peak, lock = [0], [0], threading.Lock()

        def slow_capture(*args, **kwargs):
            with lock:
                live[0] += 1
                peak[0] = max(peak[0], live[0])
            time.sleep(0.6)
            with lock:
                live[0] -= 1
            return bc.CaptureResult(ok=True)

        good = bc.CanaryVerdict(True, "ok", fingerprint="fake-fp")
        results = []
        with patch.object(bc, "run_canary", return_value=good), \
             patch.object(bc, "find_chrome", return_value=_FakeChrome()), \
             patch.object(bc, "_run_capture", side_effect=slow_capture):
            threads = [threading.Thread(target=lambda: results.append(bc.capture_html("<p>x</p>", timeout_s=5)))
                       for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for _ in range(bc.MAX_CONCURRENT_CAPTURES):   # occupy every slot, then ask once more
                bc._CAPTURE_SLOTS.acquire()
            try:
                started = time.monotonic()
                busy = bc.capture_html("<p>x</p>", timeout_s=1.5)
            finally:
                for _ in range(bc.MAX_CONCURRENT_CAPTURES):
                    bc._CAPTURE_SLOTS.release()
        self.assertEqual(bc.MAX_CONCURRENT_CAPTURES, 2)
        self.assertEqual(peak[0], 2)
        self.assertEqual(len(results), 4)
        self.assertTrue(all(r.ok for r in results))
        self.assertFalse(busy.ok)
        self.assertIn("busy", busy.reason)
        self.assertLess(time.monotonic() - started, 1.5)

    def test_passing_canary_is_cached_but_transient_failures_are_not(self):
        good = bc.CanaryVerdict(True, "zero decoy connections", fingerprint="fake-fp")
        slow = bc.CanaryVerdict(False, "canary capture failed: timeout", fingerprint="fake-fp")
        with patch.object(bc, "find_chrome", return_value=_FakeChrome()), \
             patch.object(bc.os, "access", return_value=True), \
             patch.object(bc, "_run_canary_once", side_effect=[slow, good]) as once:
            self.assertFalse(bc.run_canary().passed)
            self.assertTrue(bc.run_canary().passed)
            self.assertTrue(bc.run_canary().passed)
        self.assertEqual(once.call_count, 2)


# ===================================================================================== live tests
SENTINEL_TEXT = "QWEN4-SENTINEL-" + secrets.token_hex(6)

_KERNEL_PROBE = r'''
import ctypes, json, os, socket, subprocess, sys
names, sentinel, tmp = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
bp = ctypes.c_uint32.in_dll(lib, "bootstrap_port")
res = {"lookup": {}, "pid": os.getpid()}
for n in names + ["com.google.Chrome.MachPortRendezvousServer.%d" % os.getpid()]:
    port = ctypes.c_uint32(0)
    res["lookup"][n] = lib.bootstrap_look_up(bp, n.encode(), ctypes.byref(port))
port = ctypes.c_uint32(0)
res["register_other"] = lib.bootstrap_check_in(bp, b"com.google.Chrome.MachPortRendezvousServer.1", ctypes.byref(port))
def attempt(key, fn):
    try:
        fn(); res[key] = "ok"
    except Exception as exc:
        res[key] = type(exc).__name__
attempt("read_users", lambda: open(sentinel).read())
attempt("write_outside", lambda: open("/private/tmp/qwen4_capture_outside_probe.txt", "w").write("x"))
attempt("write_inside", lambda: open(os.path.join(tmp, "inside.txt"), "w").write("x"))
attempt("tcp_connect", lambda: socket.create_connection(("127.0.0.1", int(sys.argv[4])), timeout=1))
attempt("udp_send", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("127.0.0.1", int(sys.argv[4]))))
attempt("tcp_bind", lambda: socket.socket().bind(("127.0.0.1", 0)))
attempt("unix_bind_tmp", lambda: socket.socket(socket.AF_UNIX).bind(os.path.join(tmp, "s.sock")))
attempt("unix_dns", lambda: socket.socket(socket.AF_UNIX).connect("/private/var/run/mDNSResponder"))
attempt("dns", lambda: socket.getaddrinfo("example.com", 80))
attempt("exec_shell", lambda: subprocess.run(["/bin/sh", "-c", "true"], check=True))
print(json.dumps(res))
'''


@unittest.skipUnless(LIVE, "Google Chrome / sandbox-exec not available")
class KernelProfileTests(unittest.TestCase):
    """Run a probe process under the *exact* browser profile (plus python exec, test-only)."""

    def test_profile_enforces_allow_list_block_list_files_and_network(self):
        sentinel = ROOT / "tests" / f".qwen4_capture_sentinel_{secrets.token_hex(4)}.txt"
        sentinel.write_text(SENTINEL_TEXT)
        decoy = bc._Decoy()
        tmp = os.path.realpath(tempfile.mkdtemp(prefix="qwen4_capture_probe_", dir="/tmp"))
        try:
            profile = bc.build_browser_profile(tmp, CHROME, _extra_exec=("/usr/bin/python3",))
            names = sorted(bc.MACH_ALLOW) + sorted(bc.MACH_BLOCK) + [
                "com.google.Keystone.Agent", "com.google.Chrome.MachPortRendezvousServer.1",
                "com.apple.CoreServices.coreservicesd", "com.apple.dock.server", "com.apple.tccd.system"]
            run = subprocess.run(
                ["/bin/sh", "-c", 'exec /usr/bin/sandbox-exec -D BROWSER_PID=$$ -p "$1" /usr/bin/python3 -I -c "$2" '
                 '"$3" "$4" "$5" "$6"', "probe", profile, _KERNEL_PROBE, json.dumps(names), str(sentinel), tmp,
                 str(decoy.tcp_port)],
                capture_output=True, text=True, timeout=60, cwd=tmp, env={"PATH": "/usr/bin:/bin", "HOME": tmp})
            res = json.loads(run.stdout)
        finally:
            decoy.close()
            sentinel.unlink()
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
        denied = 1100  # BOOTSTRAP_NOT_PRIVILEGED: refused by the sandbox before launchd answers
        for name in bc.MACH_ALLOW:
            self.assertEqual(res["lookup"][name], 0, name)
        for name in names[len(bc.MACH_ALLOW):]:
            self.assertEqual(res["lookup"][name], denied, name)
        own = f"com.google.Chrome.MachPortRendezvousServer.{res['pid']}"
        self.assertNotEqual(res["lookup"][own], denied, "own rendezvous name must be reachable")
        self.assertEqual(res["register_other"], denied)
        for key in ("read_users", "write_outside", "tcp_connect", "udp_send", "tcp_bind", "unix_dns", "exec_shell"):
            self.assertEqual(res[key], "PermissionError", key)
        self.assertEqual(res["dns"], "gaierror")
        self.assertEqual((res["write_inside"], res["unix_bind_tmp"]), ("ok", "ok"))
        self.assertEqual((decoy.connections, decoy.datagrams), (0, 0))
        self.assertFalse(os.path.exists("/private/tmp/qwen4_capture_outside_probe.txt"))


ANIMATIONS = {
    "canvas": ("""<!doctype html><html><body style="margin:0;background:#fff"><canvas id=c width=320 height=120>
</canvas><script>const x=document.getElementById('c').getContext('2d');let t0;
function f(t){if(t0===undefined)t0=t;const d=(t-t0)/1000;x.fillStyle='#fff';x.fillRect(0,0,320,120);
x.fillStyle='#d22';x.beginPath();x.arc(20+d*55,60,18,0,7);x.fill();requestAnimationFrame(f)}
requestAnimationFrame(f)</script></body></html>""", lambda p: p[0] > 180 and p[1] < 80 and p[2] < 80),
    "svg": ("""<!doctype html><html><body style="margin:0"><svg width=320 height=120>
<rect width=320 height=120 fill="#fff"/><circle r=18 cy=60 cx=20 fill="#22d">
<animate attributeName=cx from=20 to=300 dur=5s fill=freeze /></circle></svg></body></html>""",
            lambda p: p[2] > 180 and p[0] < 80 and p[1] < 80),
    "css": ("""<!doctype html><html><head><style>body{margin:0;background:#fff}#b{position:absolute;top:40px;
left:0;width:40px;height:40px;background:#2a2;animation:m 5s linear forwards}@keyframes m{to{left:280px}}
</style></head><body><div id=b></div></body></html>""", lambda p: p[1] > 140 and p[0] < 80 and p[2] < 80),
}


@unittest.skipUnless(LIVE, "Google Chrome / sandbox-exec not available")
class LiveCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verdict = bc.run_canary()
        assert verdict.passed, verdict.reason

    def tearDown(self):
        self.assertEqual(capture_processes(), [], "no capture process may outlive a capture")

    def test_canary_passes_with_zero_decoy_connections(self):
        verdict = bc.run_canary(force=True)
        self.assertTrue(verdict.passed, verdict.reason)
        self.assertEqual((verdict.decoy_tcp_connections, verdict.decoy_udp_datagrams), (0, 0))
        self.assertEqual(verdict.page_successes, [])
        self.assertGreaterEqual(verdict.page_attempts, 25)
        self.assertTrue(bc.capture_status()[0])

    def test_canary_fails_when_its_page_never_runs(self):
        with patch.object(bc, "canary_page", return_value="<p>no script here</p>"):
            verdict = bc._run_canary_once(CHROME, timeout_s=20)
        self.assertFalse(verdict.passed)
        self.assertEqual(verdict.reason, "canary page did not run")

    def test_each_layer_alone_and_the_canary_detects_leaks(self):
        off = {"seatbelt_network": False, "browser_flags": False, "preferences": False, "fetch": False, "csp": False}

        def canary(**on):
            return bc._run_canary_once(CHROME, timeout_s=25, layers={**off, **on}, include_external=False)

        # Mutation: with every layer removed the canary must fail and the decoy must see each vector.
        leak = canary()
        self.assertFalse(leak.passed)
        self.assertGreaterEqual(leak.decoy_tcp_connections, 15)
        seen = " ".join(leak.decoy_requests)
        for path in ("/fetch", "/xhr", "/style.css", "/script.js", "/img.png", "/font.woff", "/beacon", "/es",
                     "/ws", "/worker", "/import.js", "/frame", "/form", "/nav"):
            self.assertIn(path + " ", seen, path)
        # The kernel layer alone and the browser layer alone each block everything.
        for layers in ({"seatbelt_network": True}, {"browser_flags": True}):
            verdict = canary(**layers)
            self.assertTrue(verdict.passed, (layers, verdict.reason, verdict.decoy_requests))
        # The page-side layers together block everything too.
        verdict = canary(csp=True, fetch=True, preferences=True)
        self.assertTrue(verdict.passed, verdict.decoy_requests)
        # CSP alone stops every subresource; only the top-level navigation and bare preconnects get out.
        csp = canary(csp=True)
        self.assertTrue(set(csp.decoy_requests) <= {"GET /nav HTTP/1.1", "(connect only)"}, csp.decoy_requests)
        # Request interception alone stops every request; at most bare TCP preconnects (no bytes) get out.
        fetch = canary(fetch=True)
        self.assertTrue(set(fetch.decoy_requests) <= {"(connect only)"}, fetch.decoy_requests)
        self.assertGreater(fetch.blocked_requests, 10)

    def test_canvas_svg_and_css_animations_move_between_frames(self):
        for name, (html, match) in ANIMATIONS.items():
            result = bc.capture_html(html, width=320, height=120, frame_times_ms=(500, 1500, 3000))
            self.assertTrue(result.ok, (name, result.reason))
            self.assertEqual([f.at_ms for f in result.frames], [500, 1500, 3000])
            for frame in result.frames:
                self.assertEqual(bc.validate_png(frame.png, 320, 120), (320, 120))
            self.assertEqual(len({f.sha256 for f in result.frames}), 3, name)
            xs = [centroid_x(f.png, match) for f in result.frames]
            self.assertTrue(all(x is not None for x in xs), (name, xs))
            self.assertTrue(xs[0] + 30 < xs[1] < xs[2] - 30, (name, xs))   # ~56 px/s, real-time clock
            self.assertEqual(result.lingering_processes, 0)
        still = bc.capture_html("<body style='background:#fc0'><h1>still</h1>", width=200, height=100,
                                frame_times_ms=(200, 900))
        self.assertTrue(still.ok, still.reason)
        self.assertEqual(still.frames[0].sha256, still.frames[1].sha256)

    def test_click_by_id_is_trusted_and_errors_are_collected(self):
        html = """<html><body style="margin:0;background:#fff"><button id="go" style="width:120px;height:60px">Go</button>
<script>document.getElementById('go').addEventListener('click', e => {
  if (e.isTrusted) document.body.style.background = '#00f'; });
console.error('qwen4-console-error'); setTimeout(() => { throw new Error('qwen4-thrown'); }, 50);</script></body></html>"""
        result = bc.capture_html(html, width=240, height=160, frame_times_ms=(300, 900),
                                 clicks=((500, "go"), (600, "missing")))
        self.assertTrue(result.ok, result.reason)
        self.assertEqual([(c["id"], c["clicked"]) for c in result.clicks], [("go", True), ("missing", False)])
        self.assertEqual(result.clicks[1]["error"], "not found")
        _, _, before = decode_png(result.frames[0].png)
        _, _, after = decode_png(result.frames[1].png)
        self.assertEqual(before[150][200], (255, 255, 255))
        self.assertEqual(after[150][200], (0, 0, 255))
        joined = "\n".join(result.errors)
        self.assertIn("qwen4-console-error", joined)
        self.assertIn("qwen4-thrown", joined)

    def test_virtual_clock_fast_forwards_timers(self):
        html = "<body style='background:#fff'><script>setTimeout(()=>document.body.style.background='#0a0',4000)</script>"
        started = time.monotonic()
        result = bc.capture_html(html, width=100, height=80, frame_times_ms=(3500, 4500), clock="virtual")
        self.assertTrue(result.ok, result.reason)
        self.assertLess(time.monotonic() - started, 4.0, "virtual time must not wait 4.5 s of real time")
        self.assertEqual(decode_png(result.frames[0].png)[2][40][50], (255, 255, 255))
        self.assertEqual(decode_png(result.frames[1].png)[2][40][50], (0, 170, 0))

    def test_render_html_screenshot_writes_a_real_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "shot.png"
            self.assertEqual(svg_runtime.render_html_screenshot("<body style='background:#123'>hi", out), str(out))
            self.assertEqual(bc.validate_png(out.read_bytes(), 960, 720), (960, 720))

    def test_v6_visual_tie_break_receives_real_screenshots(self):
        from src.core import max_engine
        from test_p0_infrastructure import FakeTransport, events
        client = FakeTransport(vision=True)
        client.respond = lambda path, payload: events("B")
        result = max_engine.MaxRunResult("max_v6", "html_svg", "", 0, 0, 0, 0, 0)
        run = max_engine._SolveRun(client, result, None, None, None)
        run.tokens_left = 40
        verdict = dict(passed=True, score=1.0)
        candidates = [(verdict, 0.9, "<body style='background:#c00'><h1>A</h1>"),
                      (verdict, 0.2, "<body style='background:#0c0'><h1>B</h1>")]
        winner = run._choose_web_candidate("Draw a scene", candidates, 41)
        self.assertEqual(result.diagnostics.get("web_visual_review"), "B")
        self.assertIs(winner, candidates[1])   # odd seed keeps the ranked order, so "B" is candidates[1]
        images = [part["image_url"]["url"] for part in client.calls[0][1]["messages"][1]["content"]
                  if part.get("type") == "image_url"]
        self.assertEqual(len(images), 2)
        for url in images:
            png = base64.b64decode(url.split(",", 1)[1])
            self.assertEqual(bc.validate_png(png, 960, 720), (960, 720))


@unittest.skipUnless(LIVE, "Google Chrome / sandbox-exec not available")
class AdversarialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verdict = bc.run_canary()
        assert verdict.passed, verdict.reason

    def tearDown(self):
        self.assertEqual(capture_processes(), [], "no capture process may outlive a capture")

    def assertContained(self, result, timeout_s):
        self.assertLess(result.elapsed_s, timeout_s + 4.0)
        self.assertEqual(result.lingering_processes, 0)
        self.assertLessEqual(result.peak_processes, bc.DEFAULT_MAX_PROCESSES)
        self.assertLessEqual(len(result.errors), bc.MAX_ERRORS)
        self.assertTrue(all(len(e) <= bc.MAX_ERROR_CHARS + 1 for e in result.errors))

    def test_page_cannot_read_user_files(self):
        sentinel = ROOT / "tests" / f".qwen4_capture_sentinel_{secrets.token_hex(4)}.txt"
        sentinel.write_text(SENTINEL_TEXT)
        url = sentinel.as_uri()
        try:
            html = f"""<body><iframe id=f src="{url}"></iframe><img src="{url}"><script>
window.__r = [];
fetch("{url}").then(r => r.text()).then(t => window.__r.push('fetch:' + t), () => window.__r.push('blocked'));
const x = new XMLHttpRequest(); try {{ x.open('GET', "{url}"); x.onload = () => window.__r.push('xhr:' + x.responseText);
x.onerror = () => window.__r.push('blocked'); x.send(); }} catch (e) {{ window.__r.push('blocked'); }}
</script>"""
            result = bc._run_capture(CHROME, html, width=320, height=200, frame_times_ms=(800,), clicks=(),
                                     clock="real", timeout_s=15, cancel_event=None, max_processes=24,
                                     max_rss_mb=1536, max_disk_mb=256,
                                     probe="JSON.stringify([window.__r, document.documentElement.outerHTML])")
            self.assertTrue(result.ok, result.reason)
            self.assertNotIn(SENTINEL_TEXT, result.probe)
            self.assertIn("blocked", result.probe)

            # Kernel layer alone: Chrome itself (browser-initiated navigation, no web security) cannot
            # read /Users, while an allowed system file proves file:// works at all.
            def navigate(cap):
                texts = []
                for target in ("file:///System/Library/CoreServices/SystemVersion.plist", url):
                    cap.b.call("Page.navigate", {"url": target}, session=cap.session)
                    cap.b.sleep_until(time.monotonic() + 0.8)
                    texts.append(cap.evaluate_probe("document.documentElement.innerText"))
                cap.result.probe = texts
            layers = {"browser_flags": False, "preferences": False, "fetch": False, "csp": False}
            result = bc._run_capture(CHROME, "<p>x</p>", width=320, height=200, frame_times_ms=(100,), clicks=(),
                                     clock="real", timeout_s=15, cancel_event=None, max_processes=24,
                                     max_rss_mb=1536, max_disk_mb=256, layers=layers, before_probe=navigate)
            self.assertTrue(result.ok, result.reason)
            self.assertIn("ProductVersion", result.probe[0])
            self.assertNotIn(SENTINEL_TEXT, result.probe[1] or "")
        finally:
            sentinel.unlink()

    def test_page_cannot_write_outside_or_download(self):
        name = f"qwen4_capture_dl_{secrets.token_hex(4)}.txt"
        html = f"""<body><a id="dl" download="{name}" href="data:text/plain,hello" style="display:block;width:200px;
height:80px;background:#ccc">download</a><script>setTimeout(() => {{ try {{ showSaveFilePicker(); }} catch (e) {{}} }}, 10)
</script></body>"""
        result = bc.capture_html(html, width=320, height=200, frame_times_ms=(300, 1500), clicks=((500, "dl"),))
        self.assertTrue(result.ok, result.reason)
        self.assertTrue(result.clicks[0]["clicked"])
        for folder in (Path.home() / "Downloads", Path("/private/tmp"), ROOT):
            self.assertFalse((folder / name).exists(), folder)

    def test_infinite_loop_is_cut_off_by_the_deadline(self):
        result = bc.capture_html("<body>x<script>while (true) {}</script>", width=200, height=100,
                                 frame_times_ms=(500,), timeout_s=6)
        self.assertFalse(result.ok)
        self.assertRegex(result.reason, "timeout|unresponsive")
        self.assertContained(result, 6)

    def test_process_bombs_are_contained(self):
        html = """<body><button id="b" onclick="for (let i = 0; i < 200; i++) window.open('about:blank')">b</button>
<script>const u = URL.createObjectURL(new Blob(['for(;;){}']));
for (let i = 0; i < 64; i++) { try { new Worker(u); } catch (e) {} }
for (let i = 0; i < 60; i++) { const f = document.createElement('iframe'); f.src = 'data:text/html,<p>' + i; document.body.appendChild(f); }
for (let i = 0; i < 50; i++) window.open('about:blank');</script>"""
        result = bc.capture_html(html, width=320, height=240, frame_times_ms=(400, 1500), clicks=((800, "b"),),
                                 timeout_s=12)
        self.assertContained(result, 12)
        # The kernel forbids exec of anything but Chrome's helpers; the watchdog caps what is left.
        capped = bc.capture_html("<p>x</p>", width=100, height=100, frame_times_ms=(1500,), max_processes=3)
        self.assertFalse(capped.ok)
        self.assertEqual(capped.reason, "process limit exceeded")
        self.assertContained(capped, bc.DEFAULT_TIMEOUT_S)

    def test_huge_output_and_memory_are_capped(self):
        flood = bc.capture_html("<script>const s = 'x'.repeat(1 << 20); for (let i = 0; i < 400; i++) console.error(s)"
                                "</script>", width=100, height=100, frame_times_ms=(1000,), timeout_s=15)
        self.assertFalse(flood.ok)
        self.assertEqual(flood.reason, "protocol output limit exceeded")
        self.assertEqual(len(flood.errors), bc.MAX_ERRORS)
        self.assertContained(flood, 15)
        canvas = bc.capture_html("<canvas id=c width=16000 height=16000></canvas><script>const x = document"
                                 ".getElementById('c').getContext('2d'); x.fillStyle = 'red'; x.fillRect(0, 0, 16000, 16000)"
                                 "</script>", width=100, height=100, frame_times_ms=(1000,), timeout_s=15)
        self.assertFalse(canvas.ok)
        self.assertEqual(canvas.reason, "memory limit exceeded")
        self.assertContained(canvas, 15)
        heap = bc.capture_html("<script>const a = []; for (;;) a.push(new Array(1e6).fill(Math.random()))</script>",
                               width=100, height=100, frame_times_ms=(1000,), timeout_s=15)
        self.assertFalse(heap.ok)
        self.assertIn(heap.reason, ("renderer crashed", "memory limit exceeded"))
        self.assertContained(heap, 15)
        disk = bc.capture_html("<p>x</p>", width=100, height=100, frame_times_ms=(2500,), max_disk_mb=0.2)
        self.assertEqual(disk.reason, "disk limit exceeded")
        self.assertContained(disk, bc.DEFAULT_TIMEOUT_S)

    def test_cancel_stops_a_capture_quickly(self):
        import threading
        cancel = threading.Event()
        threading.Timer(1.2, cancel.set).start()
        result = bc.capture_html("<p>x</p>", width=100, height=100, frame_times_ms=(8000,), cancel_event=cancel)
        self.assertEqual(result.reason, "cancelled")
        self.assertContained(result, 3)


if __name__ == "__main__":
    unittest.main()
