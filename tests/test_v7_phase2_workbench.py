"""Phase 2-7: the read-only workbench server - anti-remote-control guards first, then the API and live stream."""
import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness.sessions import SessionStore  # noqa: E402
from src.server.app import PAGE_CSP, Workbench  # noqa: E402


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = SessionStore(Path(self.tmp.name) / "ws")
        self.session = self.store.create("demo <script>alert(1)</script>", "solo")
        self.session.workspace.write_text("index.html", "<h1>hi</h1>")
        self.session.sink("solo").emit("answer", text="<img src=x onerror=alert(1)>", ledger="ok")
        self.bench = Workbench(self.store, memory_probe=lambda: {"free_pct": 42}).start()
        self.host = f"127.0.0.1:{self.bench.port}"

    def tearDown(self):
        self.bench.stop()
        self.session.close()
        self.tmp.cleanup()

    def request(self, path, *, token=True, host=None, origin=None, method="GET"):
        conn = http.client.HTTPConnection("127.0.0.1", self.bench.port, timeout=10)
        headers = {"Host": host or self.host}
        if token:
            headers["Authorization"] = f"Bearer {self.bench.token if token is True else token}"
        if origin:
            headers["Origin"] = origin
        conn.request(method, path, headers=headers)
        res = conn.getresponse()
        body = res.read()
        conn.close()
        return res, body

    # ------------------------------------------------------------------ guards
    def test_listens_on_loopback_only(self):
        self.assertEqual(self.bench.httpd.server_address[0], "127.0.0.1")
        with self.assertRaises(ValueError):
            Workbench(self.store, host="0.0.0.0")

    def test_dns_rebinding_host_is_refused(self):
        for host in ("evil.example", "evil.example:%d" % self.bench.port, "127.0.0.1:1", "0.0.0.0:%d" % self.bench.port):
            res, _ = self.request("/api/sessions", host=host)
            self.assertEqual(res.status, 403, host)
            res, _ = self.request("/", host=host, token=False)
            self.assertEqual(res.status, 403, host)
        res, _ = self.request("/api/sessions", host=f"localhost:{self.bench.port}")
        self.assertEqual(res.status, 200)

    def test_cross_site_origin_is_refused_and_no_cors(self):
        res, _ = self.request("/api/sessions", origin="https://evil.example")
        self.assertEqual(res.status, 403)
        res, _ = self.request("/api/sessions", origin=f"http://{self.host}")
        self.assertEqual(res.status, 200)
        self.assertIsNone(res.getheader("Access-Control-Allow-Origin"))
        res, _ = self.request("/api/sessions", method="OPTIONS", token=False, origin="https://evil.example")
        self.assertEqual(res.status, 403)

    def test_token_required_for_every_api_call(self):
        for token in (False, "wrong", self.bench.token[:-1]):
            res, _ = self.request("/api/sessions", token=token)
            self.assertEqual(res.status, 401, token)
        res, _ = self.request(f"/api/sessions/{self.session.id}/stream", token=False)
        self.assertEqual(res.status, 401)

    def test_read_only_for_now(self):
        for method in ("POST", "PUT", "DELETE"):
            res, _ = self.request("/api/sessions", method=method)
            self.assertEqual(res.status, 405)
            res, _ = self.request("/api/sessions", method=method, token=False)
            self.assertEqual(res.status, 401)

    def test_page_headers(self):
        res, body = self.request("/", token=False)
        self.assertEqual(res.status, 200)
        self.assertEqual(res.getheader("Content-Security-Policy"), PAGE_CSP)
        self.assertIn("script-src 'self'", PAGE_CSP)
        self.assertIn("frame-ancestors 'none'", PAGE_CSP)
        self.assertEqual(res.getheader("X-Frame-Options"), "DENY")
        self.assertEqual(res.getheader("Cache-Control"), "no-store")
        self.assertIn(b"/app.js", body)

    def test_page_never_injects_text_as_html(self):
        script = (ROOT / "web/app.js").read_text()
        for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            self.assertNotIn(forbidden, script)

    def test_traversal_is_refused(self):
        for path in ("/../src/server/app.py", "/web/../README.md", "/api/sessions/..%2f..%2fetc",
                     f"/api/sessions/{self.session.id}/file?path=../session.json",
                     f"/api/sessions/{self.session.id}/file?path=/etc/hosts"):
            res, body = self.request(path)
            self.assertIn(res.status, (400, 404), path)
            self.assertNotIn(b"schema", body)

    # ------------------------------------------------------------------ API
    def test_api_returns_sessions_events_files_and_status(self):
        res, body = self.request("/api/sessions")
        rows = json.loads(body)
        self.assertEqual(rows[0]["title"], "demo <script>alert(1)</script>", "served as JSON data, not markup")
        self.assertTrue(res.getheader("Content-Type").startswith("application/json"))
        events = json.loads(self.request(f"/api/sessions/{self.session.id}/events?since=1")[1])
        self.assertEqual([e["type"] for e in events], ["answer"])
        files = json.loads(self.request(f"/api/sessions/{self.session.id}/files")[1])
        self.assertEqual(files, [{"path": "index.html", "bytes": 11}])
        text = json.loads(self.request(f"/api/sessions/{self.session.id}/file?path=index.html")[1])
        self.assertEqual(text["text"], "<h1>hi</h1>")
        self.assertEqual(json.loads(self.request("/api/status")[1])["memory"], {"free_pct": 42})

    def test_live_stream_delivers_new_events(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.bench.port, timeout=10)
        conn.request("GET", f"/api/sessions/{self.session.id}/stream?since=0",
                     headers={"Host": self.host, "Authorization": f"Bearer {self.bench.token}"})
        res = conn.getresponse()
        self.assertEqual(res.status, 200)
        self.assertEqual(res.getheader("X-Accel-Buffering"), "no")
        live_res, live_body = self.request(f"/api/sessions/{self.session.id}/live")
        self.assertEqual(live_res.status, 200)
        self.assertGreaterEqual(json.loads(live_body).get("seq", 0), 2)
        threading.Timer(0.8, lambda: self.session.sink("solo").emit("todo", items=[{"text": "x", "status": "done"}])).start()
        seen, deadline = [], time.monotonic() + 8
        while time.monotonic() < deadline and "todo" not in seen:
            line = res.fp.readline()
            if line.strip() and not line.strip().isalnum():
                try:
                    seen.append(json.loads(line)["type"])
                except ValueError:
                    pass
        conn.close()
        self.assertEqual(seen[:2], ["session_created", "answer"])
        self.assertIn("todo", seen, "an event appended after connecting arrives on the open stream")

    def test_live_stream_signals_replaced_history_even_if_sequence_numbers_regrow(self):
        s = self.session
        target = s.append("user_message", agent="host", text="old")
        s.append("answer", agent="solo", text="old answer")
        cutoff = s.seq
        stream_path = f"/api/sessions/{s.id}/stream?since={cutoff - 1}"
        headers = {"Host": self.host, "Authorization": f"Bearer {self.bench.token}"}
        conn = http.client.HTTPConnection("127.0.0.1", self.bench.port, timeout=5)
        self.addCleanup(conn.close)
        conn.request("GET", stream_path, headers=headers)
        res = conn.getresponse()
        generation = res.getheader("X-Event-Log")
        self.assertTrue(generation)
        self.assertEqual(json.loads(res.readline())["text"], "old answer")
        s.rewind_before(target["seq"])
        s.append("user_message", agent="host", text="replacement")
        s.append("answer", agent="solo", text="replacement answer with more bytes")
        s.append("answer", agent="solo", text="past cutoff")
        self.assertGreater(s.seq, cutoff)
        self.assertEqual(json.loads(res.readline()), {"type": "session_rewound"})
        self.assertEqual(res.read(), b"")
        # A tab can also lose its connection during an edit, then try to resume the old log.
        conn.request("GET", stream_path + f"&generation={generation}", headers=headers)
        res = conn.getresponse()
        self.assertEqual(json.loads(res.readline()), {"type": "session_rewound"})
        self.assertEqual(res.read(), b"")


if __name__ == "__main__":
    unittest.main()
