"""Tests for host-mediated automatic web search, SSRF validation, and Workbench Web toggle wiring."""
import datetime
import http.client
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from email.message import Message
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness.core import HarnessCore, QUICK_SYSTEM  # noqa: E402
from src.harness.tools import ToolContext  # noqa: E402
from src.harness.workspace import Workspace  # noqa: E402
from src.harness.sessions import SessionStore  # noqa: E402
from src.harness.web_search import (  # noqa: E402
    SearchHit,
    _SafeRedirectHandler,
    fetch_url,
    html_to_text,
    parse_bing_rss,
    parse_ddg_lite,
    validate_public_url,
    web_search_status,
    web_tools,
    with_web_prompt,
)
from src.core.deepconf import DeepConfClient  # noqa: E402
from src.server.app import Workbench  # noqa: E402
from tests.fake_llama_server import FakeLlamaServer  # noqa: E402


def _fake_resolve(mapping):
    def resolve(host, port, type=0):
        ips = mapping.get(host)
        if not ips:
            raise socket.gaierror(f"unknown {host}")
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))
                for ip in ips]
    return resolve


class SSRFValidationTests(unittest.TestCase):
    def test_refuses_local_private_and_non_http_urls(self):
        bad = [
            "",
            "file:///etc/passwd",
            "ftp://example.com/a",
            "javascript:alert(1)",
            "https://user:pass@example.com/",
            "http://localhost/api",
            "http://foo.localhost/",
            "http://printer.local/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://intranet/secret",
            "http://127.0.0.1:8793/api/status",
            "http://[::1]:8793/",
            "http://[::ffff:127.0.0.1]/",
            "http://10.0.0.1/",
            "http://172.16.0.1/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/",
            "http://0.0.0.0/",
            "http://198.18.0.1/",  # raw fake-IP literal must still be refused
        ]
        for url in bad:
            with self.assertRaises(ValueError, msg=f"should refuse {url}"):
                validate_public_url(url, resolve=_fake_resolve({}))

    def test_refuses_dns_rebinding_to_private_or_loopback(self):
        resolver = _fake_resolve({
            "rebind.example": ["93.184.216.34", "127.0.0.1"],
            "lan.example": ["192.168.0.5"],
            "v6local.example": ["::1"],
            "v4mapped.example": ["::ffff:10.0.0.2"],
        })
        for host in ("rebind.example", "lan.example", "v6local.example", "v4mapped.example"):
            with self.assertRaises(ValueError, msg=host):
                validate_public_url(f"https://{host}/page", resolve=resolver)

    def test_allows_public_domains_and_macos_tun_fake_ip_for_domains(self):
        resolver = _fake_resolve({
            "example.com": ["93.184.216.34"],
            "proxied.example.org": ["198.18.0.149"],
        })
        self.assertEqual(validate_public_url("https://example.com/docs", resolve=resolver), "https://example.com/docs")
        self.assertEqual(validate_public_url("https://proxied.example.org/a", resolve=resolver),
                         "https://proxied.example.org/a")
        self.assertEqual(validate_public_url("https://93.184.216.34/", resolve=resolver), "https://93.184.216.34/")

    def test_proxy_defers_public_domain_dns_failure_while_still_blocking_private_targets(self):
        proxies = {"http": "http://127.0.0.1:12450", "https": "http://127.0.0.1:12450"}
        failing = _fake_resolve({})
        self.assertEqual(
            validate_public_url("https://www.weather.com.cn/weather/101280601.shtml", resolve=failing, proxies=proxies),
            "https://www.weather.com.cn/weather/101280601.shtml",
        )
        # Without a proxy, unresolved hostnames are still refused.
        with self.assertRaises(ValueError):
            validate_public_url("https://www.weather.com.cn/weather/101280601.shtml", resolve=failing, proxies={})
        # Even with a proxy, local/private targets and non-http schemes remain strictly blocked.
        for bad in ("http://127.0.0.1:8793/", "http://169.254.169.254/", "http://localhost/",
                    "http://printer.local/", "http://intranet/secret", "file:///etc/passwd"):
            with self.assertRaises(ValueError, msg=bad):
                validate_public_url(bad, resolve=failing, proxies=proxies)

    def test_proxy_bounds_hung_local_dns_instead_of_stalling_30s(self):
        proxies = {"http": "http://127.0.0.1:12450", "https": "http://127.0.0.1:12450"}
        release = threading.Event()

        def hanging_dns(host, port, type=0):
            release.wait(2.0)
            raise OSError("dns stalled")

        t0 = time.monotonic()
        try:
            got = validate_public_url(
                "https://www.weather.com.cn/weather/101280601.shtml",
                resolve=hanging_dns,
                proxies=proxies,
                dns_timeout=0.05,
            )
        finally:
            release.set()
        elapsed = time.monotonic() - t0
        self.assertEqual(got, "https://www.weather.com.cn/weather/101280601.shtml")
        self.assertLess(elapsed, 0.5, f"hung local DNS should defer to proxy quickly, took {elapsed:.2f}s")

        # Fast local DNS pointing to private IP MUST still be blocked even under a proxy!
        private_dns = _fake_resolve({"evil.example.com": ["127.0.0.1"]})
        with self.assertRaises(ValueError):
            validate_public_url("https://evil.example.com/", resolve=private_dns, proxies=proxies, dns_timeout=0.2)

    def test_read_response_enforces_wall_clock_deadline(self):
        from src.harness.web_search import _read_response

        class SlowResp:
            headers = {}

            def read(self, n):
                time.sleep(0.06)
                return b"chunk"

            read1 = read

        with self.assertRaises(TimeoutError):
            _read_response(SlowResp(), deadline=time.monotonic() + 0.08)

    def test_redirect_handler_blocks_private_redirect(self):
        import urllib.request
        handler = _SafeRedirectHandler(lambda u: validate_public_url(u, resolve=_fake_resolve({"example.com": ["93.184.216.34"]})))
        req = urllib.request.Request("https://example.com/start")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:8793/api/status")

    def test_encodes_non_ascii_public_urls_and_redirects_while_blocking_tricks(self):
        import urllib.request
        resolver = _fake_resolve({
            "wttr.in": ["5.9.243.187"],
            "zh.wikipedia.org": ["198.35.26.96"],
            "xn--mnchen-3ya.de": ["93.184.216.34"],
        })
        self.assertEqual(
            validate_public_url("https://wttr.in/深圳?format=j1&lang=zh", resolve=resolver),
            "https://wttr.in/%E6%B7%B1%E5%9C%B3?format=j1&lang=zh",
        )
        # Already-encoded % sequences are not double-encoded; spaces and fragments are encoded cleanly.
        self.assertEqual(
            validate_public_url("https://zh.wikipedia.org/wiki/深圳%20天气?q=明天#气候", resolve=resolver),
            "https://zh.wikipedia.org/wiki/%E6%B7%B1%E5%9C%B3%20%E5%A4%A9%E6%B0%94?q=%E6%98%8E%E5%A4%A9#%E6%B0%94%E5%80%99",
        )
        # Internationalized domain names normalize to ASCII punycode before DNS lookup.
        self.assertEqual(
            validate_public_url("https://münchen.de/über", resolve=resolver),
            "https://xn--mnchen-3ya.de/%C3%BCber",
        )
        # Redirect handler forwards the ASCII-encoded target URL rather than raw non-ASCII text.
        handler = _SafeRedirectHandler(lambda u: validate_public_url(u, resolve=resolver))
        req = urllib.request.Request("https://wttr.in/start")
        redirected = handler.redirect_request(req, None, 302, "Found", {}, "https://wttr.in/深圳?T")
        self.assertEqual(redirected.full_url, "https://wttr.in/%E6%B7%B1%E5%9C%B3?T")
        self.assertTrue(redirected.full_url.isascii())

        # Fullwidth loopback/private lookalikes, invalid ports, and CRLF control chars remain refused.
        for bad in (
            "http://１２７.０.０.１/",
            "http://localhost。local/",
            "https://wttr.in/深圳\r\nX-Injected: 1",
            "https://wttr.in:0/深圳",
        ):
            with self.assertRaises(ValueError, msg=f"should refuse {bad!r}"):
                validate_public_url(bad, resolve=resolver)


class ParserAndPromptTests(unittest.TestCase):
    def test_html_to_text_prefers_main_and_strips_scripts(self):
        raw = """<html><head><title>Release Notes</title><style>body{color:red}</style></head>
        <body><nav>Home Docs Download</nav><script>alert(1)</script>
        <main><h1>Python 3.12</h1><p>""" + ("Important release details about Python 3.12. " * 10) + """</p></main>
        <footer>Copyright</footer></body></html>"""
        title, text = html_to_text(raw)
        self.assertEqual(title, "Release Notes")
        self.assertIn("Python 3.12", text)
        self.assertNotIn("alert(1)", text)
        self.assertNotIn("Home Docs Download", text)

    def test_html_to_text_strips_nested_nav_and_wiki_language_boilerplate(self):
        raw = """<html><head><title>Sundar Pichai - Wikipedia</title></head>
        <body class="has-sidebar has-navbar"><main>
        <div class="vector-page-titlebar"><p>Toggle the table of contents</p>
          <div class="vector-dropdown-content"><ul><li>العربية</li><li>Deutsch</li></ul></div>
        </div>
        <div class="tianqi_pub_nav_box"><a href="/">首页</a><a href="/news">天气新闻</a></div>
        <div style="display: none">Hidden chart payload</div>
        <nav><p>Unclosed paragraph inside nav</nav>
        <div role="navigation">Jump to sidebar</div>
        <span aria-hidden="true">Hidden icon text</span>
        <aside>Related sidebar links</aside>
        <p>Sundar Pichai is the CEO of Alphabet Inc. and Google.</p>
        <footer>Privacy policy</footer>
        </main></body></html>"""
        title, text = html_to_text(raw)
        self.assertEqual(title, "Sundar Pichai - Wikipedia")
        self.assertIn("CEO of Alphabet Inc. and Google", text)
        for junk in ("Toggle the table of contents", "العربية", "Unclosed paragraph",
                     "Jump to sidebar", "Hidden icon text", "Related sidebar links", "Privacy policy",
                     "天气新闻", "Hidden chart payload"):
            self.assertNotIn(junk, text)

    def test_keyless_search_prefers_ddg_lite_over_bing_for_chinese_queries(self):
        from src.harness.web_search import search_web
        calls = []

        def fake_ddg(q, limit, timeout):
            calls.append(("ddg_lite", q))
            return [SearchHit("深圳天气预报", "https://www.weather.com.cn/weather/101280601.shtml", "晴转多云")]

        def fake_bing(q, limit, timeout):
            calls.append(("bing", q))
            return [SearchHit("深圳三日游", "https://example.com/tour", "旅游攻略")]

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TAVILY_API_KEY", None)
            os.environ.pop("BRAVE_API_KEY", None)
            with mock.patch("src.harness.web_search._search_ddg_lite", side_effect=fake_ddg), \
                 mock.patch("src.harness.web_search._search_bing_rss", side_effect=fake_bing):
                provider, hits = search_web("深圳明天天气预报", max_results=3, use_cache=False)
        self.assertEqual(provider, "ddg_lite")
        self.assertEqual(calls, [("ddg_lite", "深圳明天天气预报")])
        self.assertEqual(hits[0].title, "深圳天气预报")

        # Falls back to Bing RSS only if DuckDuckGo Lite fails.
        calls.clear()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TAVILY_API_KEY", None)
            os.environ.pop("BRAVE_API_KEY", None)
            with mock.patch("src.harness.web_search._search_ddg_lite", side_effect=RuntimeError("down")), \
                 mock.patch("src.harness.web_search._search_bing_rss", side_effect=fake_bing):
                provider, hits = search_web("深圳明天天气预报", max_results=3, use_cache=False)
        self.assertEqual(provider, "bing")
        self.assertEqual(calls, [("bing", "深圳明天天气预报")])

    def test_parse_ddg_lite_extracts_hits_and_skips_ads(self):
        sample = """<table>
        <tr><td><a rel="nofollow" href="https://duckduckgo.com/y.js?ad=1" class='result-link'>Ad</a></td></tr>
        <tr><td class='result-snippet'>Ad snippet</td></tr>
        <tr><td><a rel="nofollow" href="https://docs.python.org/3/" class='result-link'>Python Docs</a></td></tr>
        <tr><td class='result-snippet'>Official documentation for Python.</td></tr>
        <tr><td><a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa" class="result-link">Example</a></td></tr>
        <tr><td class="result-snippet">Example snippet text.</td></tr>
        </table>"""
        hits = parse_ddg_lite(sample, limit=5)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].url, "https://docs.python.org/3/")
        self.assertEqual(hits[1].url, "https://example.com/a")

    def test_parse_bing_rss(self):
        xml = b"""<?xml version="1.0" encoding="utf-8"?><rss version="2.0"><channel>
        <item><title>Alpha &amp; Beta</title><link>https://example.com/1</link><description>First hit.</description></item>
        <item><title>Second</title><link>https://example.com/2</link><description>Second hit.</description></item>
        </channel></rss>"""
        hits = parse_bing_rss(xml, limit=5)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0], SearchHit("Alpha & Beta", "https://example.com/1", "First hit."))

    def test_with_web_prompt_and_status(self):
        from src.harness.agent_loop import SOLO_SYSTEM
        prompt = with_web_prompt(QUICK_SYSTEM)
        self.assertNotIn("offline", prompt.lower())
        self.assertNotRegex(prompt, r"\d{4}-\d{2}-\d{2}")
        self.assertIn(f"Today is in {time.localtime().tm_year}", prompt)
        self.assertIn("web_search", prompt)
        self.assertIn("never claim you cannot access the internet", prompt)
        solo_prompt = with_web_prompt(SOLO_SYSTEM)
        self.assertIn("always runs offline in its sandbox", solo_prompt)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TAVILY_API_KEY", None)
            os.environ.pop("BRAVE_API_KEY", None)
            self.assertEqual(web_search_status(), {"provider": "keyless", "has_api_key": False})
        with mock.patch.dict(os.environ, {"TAVILY_API_KEY": "tvly-secret-123"}, clear=False):
            st = web_search_status()
            self.assertEqual(st, {"provider": "tavily", "has_api_key": True})
            self.assertNotIn("tvly-secret-123", json.dumps(st))


class FetchTests(unittest.TestCase):
    def fetch(self, data, content_type="text/html", **kwargs):
        class Response(io.BytesIO):
            def geturl(self):
                return "https://example.com/result"

        response = Response(data)
        response.headers = Message()
        response.headers["Content-Type"] = content_type
        validator = mock.Mock(side_effect=lambda url: url)
        with mock.patch("urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = response
            page = fetch_url("https://example.com/start", use_cache=False, validator=validator, **kwargs)
        self.assertEqual(validator.call_args_list, [mock.call("https://example.com/start"),
                                                    mock.call("https://example.com/result")])
        return page

    def test_decodes_meta_charset_http_equiv_and_legacy_fallback(self):
        for charset, meta, title, body in (
            ("gbk", "<meta charset=GBK>", "深圳天气", "预计明天有雨"),
            ("gb18030", '<meta http-equiv="content-type" content="text/html; charset=gb18030">',
             "气象站", "冷空气来袭𠀀"),
            ("gb18030", "", "深圳天气", "预计明天有雨"),
            ("big5", '<meta charset="big5">', "臺灣天氣", "明天有陽光"),
        ):
            with self.subTest(charset=charset, meta=meta):
                html = f"<html><head>{meta}<title>{title}</title></head><body><p>{body}</p></body></html>"
                page = self.fetch(html.encode(charset))
                self.assertEqual(page["title"], title)
                self.assertIn(body, page["text"])
                self.assertNotIn("\ufffd", page["text"])

    def test_json_preserves_fields_and_folds_long_arrays_within_default_size(self):
        value = {"city": "深圳", "hourly": {"temperature": list(range(5000))}, "units": "°C"}
        page = self.fetch(json.dumps(value, ensure_ascii=False, indent=2).encode(), "application/problem+json")
        compact = json.loads(page["text"])
        self.assertEqual(compact["city"], "深圳")
        self.assertEqual(compact["units"], "°C")
        self.assertEqual(compact["hourly"]["temperature"][:2], [0, 1])
        self.assertIn({"_omitted_items": 4980}, compact["hourly"]["temperature"])
        self.assertEqual(compact["hourly"]["temperature"][-1], 4999)
        self.assertTrue(page["truncated"])
        self.assertLess(len(page["text"]), 4000)
        small = self.fetch(b'{ "x" : [1, 2, 3] }', "application/json")
        self.assertEqual(small["text"], '{"x":[1,2,3]}')
        self.assertFalse(small["truncated"])

    def test_clips_json_strings_that_are_still_too_long(self):
        page = self.fetch(json.dumps({"long": "x" * 9000}).encode(), "application/json")
        self.assertTrue(page["truncated"])
        self.assertLessEqual(len(page["text"]), 4020)
        self.assertTrue(page["text"].endswith("...[truncated]"))

    def test_fetch_url_encodes_chinese_url_before_opening(self):
        class Response(io.BytesIO):
            def geturl(self):
                return "https://wttr.in/%E6%B7%B1%E5%9C%B3?format=j1&lang=zh"

        response = Response(b'{"city":"\xe6\xb7\xb1\xe5\x9c\xb3"}')
        response.headers = Message()
        response.headers["Content-Type"] = "application/json; charset=utf-8"
        resolver = _fake_resolve({"wttr.in": ["5.9.243.187"]})
        with mock.patch("urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = response
            page = fetch_url(
                "https://wttr.in/深圳?format=j1&lang=zh",
                use_cache=False,
                validator=lambda u: validate_public_url(u, resolve=resolver),
            )
        req = opener.return_value.open.call_args.args[0]
        self.assertEqual(req.full_url, "https://wttr.in/%E6%B7%B1%E5%9C%B3?format=j1&lang=zh")
        self.assertTrue(req.full_url.isascii())
        self.assertIn("深圳", page["text"])

class FastSearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workspace = Workspace(Path(tmp.name) / "files")

    def test_adaptive_prefetch_runs_in_parallel_backfills_failure_and_stops_after_budget(self):
        hits = [SearchHit(f"Result {n}", f"https://example.com/{n}", "snippet") for n in range(1, 6)]
        started = []
        first_two = threading.Barrier(2)

        def fetch(url, *, max_chars, timeout, cancel):
            rank = int(url.rsplit("/", 1)[-1])
            started.append(rank)
            if len(started) <= 2 and rank <= 2:
                first_two.wait(2)
            if rank == 2:
                raise OSError("unavailable")
            return {"url": url, "title": f"Page {rank}", "text": f"summary {rank} " + "x" * 2500}

        tool = web_tools(searcher=lambda *a, **k: ("fake", hits), fetcher=fetch)["web_search"]
        first = tool.handler({"query": "weather"}, ToolContext(self.workspace))
        self.assertEqual(sorted(started), [1, 2, 3])
        self.assertEqual(first.data["prefetched"], 2)
        self.assertLess(first.text.index("summary 1"), first.text.index("summary 3"))
        self.assertNotIn("summary 2", first.text)
        self.assertNotIn("x" * 1800, first.text)

        second = tool.handler({"query": "forecast"}, ToolContext(self.workspace))
        self.assertEqual(second.data["prefetched"], 2)

        before_third = len(started)
        third = tool.handler({"query": "deep dive"}, ToolContext(self.workspace))
        self.assertEqual(len(started), before_third)
        self.assertEqual(third.data["prefetched"], 0)
        self.assertNotIn("Prefetched result", third.text)

    def test_fast_prefetch_uses_normal_fetch_url_security_checks(self):
        public = "https://93.184.216.34/test"
        local = "http://127.0.0.1/private"
        hits = [SearchHit("Private target", local, "snippet"), SearchHit("Public page", public, "snippet")]
        response = io.BytesIO(b"<p>Readable public page.</p>")
        response.headers = Message()
        response.headers["Content-Type"] = "text/html"
        response.geturl = lambda: public
        tool = web_tools(searcher=lambda *a, **k: ("fake", hits))["web_search"]
        with mock.patch("urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = response
            result = tool.handler({"query": "fixture"}, ToolContext(self.workspace))
        self.assertTrue(result.ok)
        self.assertEqual(result.data["prefetched"], 1)
        self.assertIn("Readable public page.", result.text)
        self.assertIn("Prefetched result 2", result.text)
        self.assertEqual(opener.return_value.open.call_count, 1)
        self.assertEqual(opener.return_value.open.call_args.args[0].full_url, public)

    def test_slow_prefetch_does_not_hold_the_search_result(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        hits = [SearchHit("Slow page", "https://example.com/slow", "original snippet")]

        def fetch(*args, **kwargs):
            entered.set()
            release.wait(2)

        tool = web_tools(searcher=lambda *a, **k: ("fake", hits), fetcher=fetch)["web_search"]
        start = time.monotonic()
        with mock.patch("src.harness.web_search.PREFETCH_TIMEOUT_S", 0.15):
            result = tool.handler({"query": "fixture"}, ToolContext(self.workspace))
        self.assertTrue(entered.is_set())
        self.assertLess(time.monotonic() - start, 1)
        self.assertEqual(result.data["prefetched"], 0)
        self.assertIn("original snippet", result.text)

    def test_prefetch_grace_cap_avoids_waiting_full_timeout_for_hung_second_site(self):
        release = threading.Event()
        self.addCleanup(release.set)
        hits = [
            SearchHit("Fast page", "https://example.com/fast", "snippet 1"),
            SearchHit("Hung page", "https://example.com/hung", "snippet 2"),
        ]

        def fetch(url, **kwargs):
            if url.endswith("/fast"):
                return {"url": url, "title": "Fast", "text": "Useful forecast details. " * 20}
            release.wait(2.0)
            return None

        tool = web_tools(searcher=lambda *a, **k: ("fake", hits), fetcher=fetch)["web_search"]
        t0 = time.monotonic()
        with mock.patch("src.harness.web_search.PREFETCH_TIMEOUT_S", 2.0), \
             mock.patch("src.harness.web_search.PREFETCH_GRACE_AFTER_FIRST_S", 0.12):
            result = tool.handler({"query": "weather"}, ToolContext(self.workspace))
        elapsed = time.monotonic() - t0
        self.assertEqual(result.data["prefetched"], 1)
        self.assertIn("Useful forecast details", result.text)
        self.assertLess(elapsed, 0.8, f"should wrap up shortly after fast page lands, took {elapsed:.2f}s")


class HarnessWebSearchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = SessionStore(Path(self.tmp.name) / "ws")
        self.search_calls = []
        self.fetch_calls = []

        def fake_search(query, **kwargs):
            self.search_calls.append(query)
            return "mock", [SearchHit("Python 3.12 Release", "https://python.org/312", "Released Oct 2, 2023.")]

        def fake_fetch(url, **kwargs):
            self.fetch_calls.append(url)
            return {"url": url, "title": "Python 3.12 Release", "text": "Python 3.12.0 was released on Oct 2, 2023.",
                    "truncated": False, "content_type": "text/html"}

        self.factory = lambda: web_tools(searcher=fake_search, fetcher=fake_fetch)

    def _run_with_responder(self, responder):
        fake = FakeLlamaServer(respond=responder, n_slots=2).__enter__()
        self.addCleanup(fake.__exit__, None, None, None)
        client = DeepConfClient(fake.base_url, {})
        core = HarnessCore(client, self.store, web_tool_factory=self.factory)
        self.addCleanup(core.shutdown, 10)
        return core

    def test_quick_mode_auto_searches_when_model_decides_and_skips_when_not_needed(self):
        seen_tools = []

        def respond(body):
            msgs = body["messages"]
            tools = [t["function"]["name"] for t in (body.get("tools") or [])]
            seen_tools.append(tools)
            last_user = next(m["content"] for m in reversed(msgs) if m["role"] == "user")
            if msgs[-1]["role"] == "tool":
                if "Python 3.12.0 was released" in msgs[-1]["content"]:
                    return {"content": "Python 3.12 was released on Oct 2, 2023 (https://python.org/312)."}
                return {"tool_calls": [("fetch_url", json.dumps({"url": "https://python.org/312"}))]}
            if "release date" in last_user:
                return {"tool_calls": [("web_search", json.dumps({"query": "python 3.12 release date"}))]}
            return {"content": "2 + 2 = 4"}

        core = self._run_with_responder(respond)
        s = core.create_session("web quick", "quick")

        # 1. Question needing web: model automatically invokes web_search -> fetch_url -> answer
        core.send_message(s["id"], "What is Python 3.12 release date?", web_search=True)
        core.wait(s["id"], timeout=15)
        self.assertEqual(self.search_calls, ["python 3.12 release date"])
        self.assertEqual(self.fetch_calls, ["https://python.org/312"])
        self.assertIn("web_search", seen_tools[0])
        self.assertIn("fetch_url", seen_tools[0])

        # 2. Simple question with web_search=True: model answers directly in 1 turn, no search
        core.send_message(s["id"], "What is 2 + 2?", web_search=True)
        core.wait(s["id"], timeout=15)
        self.assertEqual(len(self.search_calls), 1)

        # 3. Same session switched to web_search=False: zero tools sent.
        core.send_message(s["id"], "Offline follow-up", web_search=False)
        core.wait(s["id"], timeout=15)
        self.assertEqual(seen_tools[-1], [])

    def test_default_search_prefetches_and_can_answer_after_one_search(self):
        requests = []

        def respond(body):
            requests.append(body)
            if body["messages"][-1]["role"] == "tool":
                self.assertIn("Prefetched result 1", body["messages"][-1]["content"])
                return {"content": "October 2, 2023."}
            return {"tool_calls": [("web_search", json.dumps({"query": "python release"}))]}

        core = self._run_with_responder(respond)
        sid = core.create_session("default prefetch chat", "quick")["id"]
        core.send_message(sid, "When was Python released?", web_search=True)
        self.assertEqual(core.wait(sid, 10)["status"], "done")
        self.assertEqual(len(requests), 2)
        self.assertEqual(self.fetch_calls, ["https://python.org/312"])

    def test_quick_web_has_ten_turns_and_date_is_in_results_only(self):
        seen = []

        def respond(body):
            seen.append(body)
            prior_calls = sum(m["role"] == "tool" for m in body["messages"])
            if prior_calls < 9:
                return {"tool_calls": [("web_search", json.dumps({"query": f"search {prior_calls}"}))]}
            return {"content": "Done."}

        core = self._run_with_responder(respond)
        sid = core.create_session("ten turns", "quick")["id"]
        with mock.patch("src.harness.web_search.datetime.date", wraps=datetime.date) as date:
            date.today.side_effect = [datetime.date(2026, 12, 8)] * 3 + [datetime.date(2026, 12, 9)] * 6
            core.send_message(sid, "Check the sources", web_search=True)
            self.assertEqual(core.wait(sid, timeout=15)["status"], "done")
        self.assertEqual(len(seen), 10)
        self.assertTrue(all(body["messages"][0] == seen[0]["messages"][0] for body in seen))
        self.assertNotRegex(seen[0]["messages"][0]["content"], r"\d{4}-\d{2}-\d{2}")
        text = [m["content"] for m in seen[-1]["messages"] if m["role"] == "tool"]
        self.assertIn("Current date: 2026-12-08", text[0])
        self.assertIn("Current date: 2026-12-09", text[-1])

    def test_web_toggles_preserve_new_and_legacy_system_messages_in_all_modes(self):
        seen = []

        def respond(body):
            seen.append(body)
            return {"content": "Done."}

        core = self._run_with_responder(respond)
        for mode, role in (("quick", "quick"), ("solo", "solo"), ("ultra", "main")):
            for legacy in (False, True):
                with self.subTest(mode=mode, legacy=legacy):
                    sid = core.create_session("keep prefix", mode)["id"]
                    old_prompt = {"role": "system", "content": "Legacy system. Web access (enabled by the user; "
                                                                 "today is 2026-12-08):"}
                    if legacy:
                        core._session(sid).sink(role).emit("message", role=role, index=0, message=old_prompt)
                    first = len(seen)
                    for enabled in (False, True, False):
                        core.send_message(sid, "Follow up", web_search=enabled)
                        self.assertEqual(core.wait(sid, timeout=10)["status"], "done")
                        body = seen[-1]
                        self.assertEqual(body["messages"][0], old_prompt if legacy else seen[first]["messages"][0])
                        tool_names = {spec["function"]["name"] for spec in body.get("tools", [])}
                        self.assertEqual("web_search" in tool_names, enabled)
                        if legacy:
                            mode_hint = "Web is available" if enabled else "Web is disabled"
                            self.assertIn(mode_hint, body["messages"][-1]["content"])
                    self.assertFalse(any(e["type"] == "messages_replaced" for e in core.events(sid)))

    def test_solo_and_workbench_api_forward_web_search_flag(self):
        seen = []

        def respond(body):
            seen.append([t["function"]["name"] for t in (body.get("tools") or [])])
            return {"content": "Done."}

        core = self._run_with_responder(respond)
        bench = Workbench(self.store, core=core).start()
        self.addCleanup(bench.stop)

        def call(path, payload=None):
            conn = http.client.HTTPConnection("127.0.0.1", bench.port, timeout=10)
            headers = {"Host": f"127.0.0.1:{bench.port}", "Authorization": f"Bearer {bench.token}"}
            body = None
            if payload is not None:
                body = json.dumps(payload).encode()
                headers["Content-Type"] = "application/json"
            conn.request("GET" if body is None else "POST", path, body=body, headers=headers)
            res = conn.getresponse()
            data = json.loads(res.read())
            conn.close()
            return res.status, data

        st_code, st = call("/api/status")
        self.assertEqual(st_code, 200)
        self.assertIn("web_search", st)
        self.assertIn("provider", st["web_search"])

        _, meta = call("/api/sessions", {"mode": "solo"})
        code, _ = call(f"/api/sessions/{meta['id']}/message", {"text": "check latest api", "web_search": True})
        self.assertEqual(code, 202)
        core.wait(meta["id"], timeout=15)
        self.assertIn("web_search", seen[-1])
        self.assertIn("fetch_url", seen[-1])
        events = core.events(meta["id"])
        user_ev = next(e for e in events if e["type"] == "user_message")
        self.assertTrue(user_ev.get("web_search"))

        # Turn off web_search on next turn: web tools disappear cleanly
        code, _ = call(f"/api/sessions/{meta['id']}/message", {"text": "work offline now", "web_search": False})
        self.assertEqual(code, 202)
        core.wait(meta["id"], timeout=15)
        self.assertNotIn("web_search", seen[-1])
        self.assertNotIn("fetch_url", seen[-1])

    def test_ultra_mode_exposes_web_tools_to_coordinator_and_subagents(self):
        seen_by_role = []

        def respond(body):
            msgs = body["messages"]
            sys_prompt = msgs[0]["content"]
            tools = [t["function"]["name"] for t in (body.get("tools") or [])]
            is_sub = "member of a small engineering team" in sys_prompt
            seen_by_role.append(("sub" if is_sub else "main", tools, "web_search" in sys_prompt))
            if is_sub:
                if msgs[-1]["role"] == "tool":
                    return {"tool_calls": [("submit_report", json.dumps({"status": "done", "summary": "Checked web docs."}))]}
                return {"tool_calls": [("web_search", json.dumps({"query": "latest lib docs"}))]}
            turns = sum(1 for m in msgs if m["role"] == "assistant")
            if turns == 0:
                return {"tool_calls": [("write_file", json.dumps({"path": "BRIEF.md", "content": "Check docs."}))]}
            if turns == 1:
                return {"tool_calls": [("spawn_subagents", json.dumps({
                    "brief_file": "BRIEF.md",
                    "tasks": [{"name": "researcher", "goal": "check docs", "owns": ["notes.md", "test_notes.py"],
                               "effort": "low", "acceptance": [{"tool": "run_tests", "path": "test_notes.py"}]}],
                }))]}
            return {"content": "Ultra finished with web support."}

        core = self._run_with_responder(respond)
        s = core.create_session("ultra web", "ultra")
        core.send_message(s["id"], "Research latest library docs", web_search=True)
        core.wait(s["id"], timeout=20)
        main_calls = [x for x in seen_by_role if x[0] == "main"]
        sub_calls = [x for x in seen_by_role if x[0] == "sub"]
        self.assertTrue(main_calls and sub_calls)
        self.assertIn("web_search", main_calls[0][1])
        self.assertIn("fetch_url", main_calls[0][1])
        self.assertTrue(main_calls[0][2])
        self.assertIn("web_search", sub_calls[0][1])
        self.assertIn("fetch_url", sub_calls[0][1])
        self.assertTrue(sub_calls[0][2])
        self.assertEqual(self.search_calls, ["latest lib docs"])


if __name__ == "__main__":
    unittest.main()
