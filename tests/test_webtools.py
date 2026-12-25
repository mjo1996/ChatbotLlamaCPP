"""Offline tests for webtools (the Exa client) with a fake opener."""

from __future__ import annotations

import io
import json
import sys
import unittest
import urllib.error
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import webtools  # noqa: E402
from webtools import (  # noqa: E402
    ExaClient,
    PageText,
    WebFetchError,
    WebSearchError,
    extract_urls,
    fetch_page_text,
    get_exa_api_key,
    parse_search_results,
    search_exa,
    validate_url,
)

NO_SLEEP = lambda _seconds: None  # noqa: E731


class FakeResponse:
    def __init__(self, body, status=200):
        if isinstance(body, str):
            body = body.encode()
        self._stream = io.BytesIO(body)
        self.status = status

    def read(self, *args):
        return self._stream.read(*args)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    """Records requests; handler(req, call_number) returns/raises."""

    def __init__(self, handler):
        self.handler = handler
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        return self.handler(req, len(self.requests))

    def payloads(self):
        return [json.loads(req.data.decode()) for req in self.requests]

    def paths(self):
        return [urllib.parse.urlparse(req.full_url).path for req in self.requests]


def make_client(opener, **kwargs):
    return ExaClient(
        api_key="test-key-123", opener=opener, sleep=NO_SLEEP, **kwargs
    )


def http_error(code, message="boom"):
    body = json.dumps({"error": message, "tag": "TEST_TAG"}).encode()
    return urllib.error.HTTPError(
        "https://api.exa.ai/search", code, "err", {}, io.BytesIO(body)
    )


class ApiKeyResolutionTests(unittest.TestCase):
    def test_exa_env_var_wins_over_exa_api_key(self):
        env = {"exa": "from-exa", "EXA_API_KEY": "from-standard"}
        self.assertEqual(get_exa_api_key(env=env), "from-exa")

    def test_exa_api_key_used_when_exa_absent(self):
        self.assertEqual(
            get_exa_api_key(env={"EXA_API_KEY": "from-standard"}), "from-standard"
        )

    def test_no_key_anywhere_is_empty(self):
        self.assertEqual(get_exa_api_key(env={}), "")

    def test_dotenv_fallback_reads_exa_entry(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("# comment\nexa=dotenv-key-xyz\nOTHER=1\n")
            self.assertEqual(
                get_exa_api_key(env={}, dotenv_path=path), "dotenv-key-xyz"
            )

    def test_dotenv_does_not_override_environment(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text("exa=dotenv-key-xyz\n")
            self.assertEqual(
                get_exa_api_key(env={"exa": "env-key"}, dotenv_path=path),
                "env-key",
            )

    def test_missing_key_search_error_names_exa_variable(self):
        client = ExaClient(api_key="", opener=FakeOpener(lambda r, n: None))
        with self.assertRaises(webtools.WebError) as ctx:
            client.search("anything")
        self.assertIn("`exa`", str(ctx.exception))


class SearchTests(unittest.TestCase):
    PAYLOAD = {
        "requestId": "r1",
        "results": [
            {
                "title": "Python release history",
                "url": "https://example.com/python",
                "publishedDate": "2023-10-02T00:00:00.000Z",
                "highlights": ["Python 3.12 was released", "in October 2023."],
            },
            {
                "title": "Duplicate entry",
                "url": "https://example.com/python",
                "highlights": ["dup"],
            },
            {"title": "No URL here", "highlights": ["nope"]},
            {
                "title": "What's new",
                "url": "https://docs.python.org/3/whatsnew/3.12.html",
                "text": "New features   and changes.",
            },
        ],
    }

    def test_search_posts_query_and_parses_results(self):
        opener = FakeOpener(lambda req, n: FakeResponse(json.dumps(self.PAYLOAD)))
        client = make_client(opener)
        results = client.search("python 3.12 release date", max_results=3)

        self.assertEqual([r.title for r in results],
                         ["Python release history", "What's new"])
        self.assertIn("October 2023", results[0].snippet)
        self.assertEqual(results[0].published_date, "2023-10-02T00:00:00.000Z")
        self.assertEqual(results[1].snippet, "New features and changes.")

        self.assertEqual(opener.paths(), ["/search"])
        payload = opener.payloads()[0]
        self.assertEqual(payload["query"], "python 3.12 release date")
        self.assertEqual(payload["numResults"], 3)
        # The fake key is sent as a header, and only there.
        self.assertEqual(opener.requests[0].get_header("X-api-key"), "test-key-123")

    def test_search_empty_query_rejected_without_request(self):
        opener = FakeOpener(lambda req, n: FakeResponse("{}"))
        with self.assertRaises(WebSearchError):
            make_client(opener).search("   ")
        self.assertEqual(opener.requests, [])

    def test_search_http_error_wrapped_and_key_not_leaked(self):
        def handler(req, n):
            raise http_error(401, "Invalid API key")

        client = make_client(FakeOpener(handler))
        with self.assertRaises(WebSearchError) as ctx:
            client.search("python")
        self.assertIn("401", str(ctx.exception))
        self.assertIn("Invalid API key", str(ctx.exception))
        self.assertNotIn("test-key-123", str(ctx.exception))

    def test_search_retries_transient_503_then_succeeds(self):
        def handler(req, n):
            if n == 1:
                raise http_error(503, "temporarily unavailable")
            return FakeResponse(json.dumps(self.PAYLOAD))

        opener = FakeOpener(handler)
        results = make_client(opener).search("python")
        self.assertEqual(len(results), 2)
        self.assertEqual(len(opener.requests), 2)

    def test_parse_search_results_dedupes_and_requires_url(self):
        results = parse_search_results(self.PAYLOAD)
        self.assertEqual(len(results), 2)
        self.assertNotIn("Duplicate entry", [r.title for r in results])

    def test_module_level_search_exa_uses_given_client(self):
        opener = FakeOpener(lambda req, n: FakeResponse(json.dumps(self.PAYLOAD)))
        results = search_exa("python", client=make_client(opener))
        self.assertEqual(results[0].url, "https://example.com/python")


class ReadTests(unittest.TestCase):
    def _contents_payload(self, url="https://example.com/page"):
        return {
            "results": [
                {
                    "title": "Example Page",
                    "url": url,
                    "text": "Readable article text about Python releases.",
                }
            ],
            "statuses": [{"id": url, "status": "success", "source": "crawled"}],
        }

    def test_read_posts_urls_and_parses_text(self):
        opener = FakeOpener(
            lambda req, n: FakeResponse(json.dumps(self._contents_payload()))
        )
        page = fetch_page_text(
            "https://example.com/page", max_chars=1234, client=make_client(opener)
        )
        self.assertTrue(page.ok)
        self.assertEqual(page.title, "Example Page")
        self.assertIn("Readable article text", page.text)
        self.assertEqual(page.error, "")

        self.assertEqual(opener.paths(), ["/contents"])
        payload = opener.payloads()[0]
        self.assertEqual(payload["urls"], ["https://example.com/page"])
        self.assertEqual(payload["text"]["maxCharacters"], 1234)

    def test_read_status_error_becomes_page_error(self):
        payload = {
            "results": [],
            "statuses": [
                {
                    "id": "https://example.com/down",
                    "status": "error",
                    "error": {"tag": "CRAWL_FAILED", "httpStatusCode": 503},
                }
            ],
        }
        opener = FakeOpener(lambda req, n: FakeResponse(json.dumps(payload)))
        page = make_client(opener).fetch_page_text("https://example.com/down")
        self.assertFalse(page.ok)
        self.assertIn("503", page.error)

    def test_read_http_failure_reports_attempts(self):
        def handler(req, n):
            raise http_error(503, "down")

        client = make_client(FakeOpener(handler), max_attempts=2)
        page = client.fetch_page_text("https://example.com/page")
        self.assertFalse(page.ok)
        self.assertEqual(page.attempts, 2)
        self.assertIn("503", page.error)

    def test_invalid_url_is_error_without_any_request(self):
        opener = FakeOpener(lambda req, n: FakeResponse("{}"))
        client = make_client(opener)
        for bad in ("ftp://example.com/x", "not a url", "https://user:pass@example.com/"):
            page = client.fetch_page_text(bad)
            self.assertFalse(page.ok, bad)
            self.assertTrue(page.error, bad)
        self.assertEqual(opener.requests, [])

    def test_read_batch_keeps_request_order_and_mixed_outcomes(self):
        def handler(req, n):
            payload = self._contents_payload()
            payload["results"][0]["url"] = "https://example.com/good"
            return FakeResponse(json.dumps(payload))

        pages = make_client(FakeOpener(handler)).read(
            ["https://example.com/good", "ftp://bad.example/x"]
        )
        self.assertEqual(
            [p.url for p in pages],
            ["https://example.com/good", "ftp://bad.example/x"],
        )
        self.assertTrue(pages[0].ok)
        self.assertFalse(pages[1].ok)


class UrlHelperTests(unittest.TestCase):
    def test_validate_url_accepts_http_and_https(self):
        self.assertEqual(
            validate_url("https://example.com/a?b=1"), "https://example.com/a?b=1"
        )
        with self.assertRaises(WebFetchError):
            validate_url("file:///etc/passwd")

    def test_extract_urls_ordered_and_deduped(self):
        text = "see https://example.com/a, then http://b.example/x. again https://example.com/a"
        self.assertEqual(
            extract_urls(text), ["https://example.com/a", "http://b.example/x"]
        )
        self.assertEqual(extract_urls("no links here"), [])


if __name__ == "__main__":
    unittest.main()
