#!/usr/bin/env python3
"""Exa-backed web search and page reading for the chatbot.

Thin stdlib-only client for Exa's REST API:

- ``POST /search``   -- web search with highlights (see :meth:`ExaClient.search`)
- ``POST /contents`` -- full text extraction for given URLs
  (see :meth:`ExaClient.read`)

The API key is taken from the environment, in this order: ``exa``,
``EXA_API_KEY``, ``EXA``. When none is set in the process environment, a
``.env`` file (current directory or next to this module) is consulted as a
fallback -- the key is read programmatically and is never printed or logged.
Real environment variables always win over ``.env`` values.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

EXA_API_BASE = "https://api.exa.ai"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_ATTEMPTS = 2

# Environment variable names checked for the Exa API key, in priority order.
# ``exa`` is the name this project uses (see README); the conventional
# ``EXA_API_KEY`` spelling is accepted as a fallback.
ENV_KEY_NAMES = ("exa", "EXA_API_KEY", "EXA")

_MISSING_KEY_MESSAGE = (
    "Exa API key is not configured. Set the `exa` environment variable "
    "(for example, add `exa=<your key>` to a .env file in the project "
    "directory)."
)


class WebError(Exception):
    """Base class for web search/fetch failures shown to the user."""


class WebSearchError(WebError):
    """A search failed."""


class WebFetchError(WebError):
    """A page read failed; ``attempts`` records how many tries were made."""

    def __init__(self, message: str, attempts: int = 1) -> None:
        super().__init__(message)
        self.attempts = attempts


@dataclass(frozen=True)
class SearchResult:
    """One Exa search hit. ``snippet`` is the page highlights, joined."""

    title: str
    url: str
    snippet: str = ""
    published_date: str = ""
    author: str = ""


@dataclass
class PageText:
    """Outcome of reading one page. ``error`` is set when reading failed."""

    url: str
    title: str = ""
    text: str = ""
    error: str = ""
    attempts: int = 1

    @property
    def ok(self) -> bool:
        return not self.error


# --------------------------------------------------------------------------
# API key resolution
# --------------------------------------------------------------------------


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a simple ``KEY=value`` .env file. Values are never logged."""
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name:
            values[name] = value
    return values


def default_dotenv_candidates() -> list[Path]:
    """Where a ``.env`` file is looked for, in order."""
    candidates: list[Path] = []
    for path in (Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"):
        if path not in candidates:
            candidates.append(path)
    return candidates


def get_exa_api_key(
    env: Mapping[str, str] | None = None,
    dotenv_path: str | Path | None = None,
) -> str:
    """Return the configured Exa API key, or ``""`` when none is set.

    Checks the environment variables in :data:`ENV_KEY_NAMES` first. When
    ``env`` is omitted (i.e. the real process environment is used) and no
    variable is set, ``.env`` files are consulted as a fallback. When an
    explicit ``env`` mapping is passed, files are only read when
    ``dotenv_path`` is given -- this keeps tests hermetic.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    for name in ENV_KEY_NAMES:
        value = (source.get(name) or "").strip()
        if value:
            return value
    if dotenv_path is not None:
        paths = [Path(dotenv_path)]
    elif env is None:
        paths = default_dotenv_candidates()
    else:
        paths = []
    for path in paths:
        values = _parse_dotenv(path)
        for name in ENV_KEY_NAMES:
            value = (values.get(name) or "").strip()
            if value:
                return value
    return ""


def validate_url(url: str) -> str:
    """Validate and return an http(s) URL fit to send to Exa for reading."""
    url = (url or "").strip()
    if not url:
        raise WebFetchError("empty URL")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise WebFetchError(f"unsupported URL scheme in {url!r} (only http/https)")
    if not parsed.hostname:
        raise WebFetchError(f"URL has no host: {url!r}")
    if parsed.username or parsed.password:
        raise WebFetchError(f"URLs with embedded credentials are refused: {url!r}")
    return url


_URL_RE = re.compile(r"https?://[^\s<>\]\)\"']+")


def extract_urls(text: str) -> list[str]:
    """Return http(s) URLs mentioned in ``text``, in order, de-duplicated."""
    seen: set[str] = set()
    urls: list[str] = []
    for match in _URL_RE.finditer(text or ""):
        url = match.group(0).rstrip(".,;:!?")
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _error_message_from_body(body: bytes) -> str:
    """Pull Exa's error message out of an error response body, if present."""
    try:
        payload = json.loads(body.decode("utf-8", errors="replace"))
    except (ValueError, UnicodeDecodeError):
        return ""
    if isinstance(payload, dict):
        for key in ("error", "message", "detail"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _snippet_from_result(item: dict) -> str:
    """Best available snippet for one Exa result: highlights, else text."""
    highlights = item.get("highlights")
    if isinstance(highlights, list):
        joined = " ".join(h.strip() for h in highlights if isinstance(h, str) and h.strip())
        if joined:
            return joined
    text = item.get("text")
    if isinstance(text, str):
        return re.sub(r"\s+", " ", text).strip()
    summary = item.get("summary")
    if isinstance(summary, str):
        return summary.strip()
    return ""


def parse_search_results(payload: dict) -> list[SearchResult]:
    """Build deduped :class:`SearchResult` rows from an Exa /search payload."""
    results: list[SearchResult] = []
    seen: set[str] = set()
    raw = payload.get("results") if isinstance(payload, dict) else None
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        url = (item.get("url") or "").strip()
        if not url or url in seen:
            continue
        seen.add(url)
        title = (item.get("title") or "").strip() or url
        published = item.get("publishedDate") or item.get("published_date") or ""
        author = item.get("author") or ""
        results.append(
            SearchResult(
                title=title,
                url=url,
                snippet=_snippet_from_result(item),
                published_date=published if isinstance(published, str) else "",
                author=author if isinstance(author, str) else "",
            )
        )
    return results


class ExaClient:
    """Minimal Exa REST client (search + contents) using only the stdlib.

    ``opener`` is injectable for tests: it is called as
    ``opener(request, timeout=seconds)`` and must return a response object
    with ``read()`` (a ``urllib.request.urlopen`` result works).
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = EXA_API_BASE,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        opener: Callable | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        # api_key=None means "resolve from the environment / .env". An
        # explicit empty string is honoured as "no key".
        self._api_key = get_exa_api_key() if api_key is None else api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep
        self._max_attempts = max(1, max_attempts)

    def __repr__(self) -> str:  # never leak the key
        return f"ExaClient(base_url={self._base_url!r}, has_key={self.has_key})"

    @property
    def has_key(self) -> bool:
        return bool(self._api_key)

    def _require_key(self) -> None:
        if not self._api_key:
            raise WebError(_MISSING_KEY_MESSAGE)

    def _post(
        self, path: str, payload: dict, error_cls: type[WebError]
    ) -> tuple[dict, int]:
        """POST JSON to Exa. Returns ``(parsed_body, attempts_used)``."""
        self._require_key()

        def fail(message: str, attempt: int) -> WebError:
            if issubclass(error_cls, WebFetchError):
                return error_cls(message, attempts=attempt)
            return error_cls(message)

        body = json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            request = urllib.request.Request(
                f"{self._base_url}{path}",
                data=body,
                method="POST",
                headers={
                    "x-api-key": self._api_key,
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": "ChatbotLlamaCPP/1.0 (exa webtools)",
                },
            )
            try:
                with self._opener(request, timeout=self._timeout) as response:
                    raw = response.read()
            except urllib.error.HTTPError as exc:
                detail = _error_message_from_body(exc.read() or b"")
                message = f"Exa request to {path} failed (HTTP {exc.code})"
                if detail:
                    message += f": {detail}"
                last_error = fail(message, attempt)
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if retryable and attempt < self._max_attempts:
                    self._sleep(0.5 * attempt)
                    continue
                raise last_error from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = fail(f"Exa request to {path} failed: {exc}", attempt)
                if attempt < self._max_attempts:
                    self._sleep(0.5 * attempt)
                    continue
                raise last_error from exc
            try:
                parsed = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError as exc:
                raise error_cls(
                    f"Exa request to {path} returned unparseable JSON"
                ) from exc
            if not isinstance(parsed, dict):
                raise error_cls(f"Exa request to {path} returned unexpected JSON")
            return parsed, attempt
        raise last_error or error_cls(f"Exa request to {path} failed")

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        """Search the web with Exa; returns highlights as snippets."""
        query = (query or "").strip()
        if not query:
            raise WebSearchError("empty search query")
        results_count = max(1, min(100, int(max_results)))
        payload = {
            "query": query,
            "type": "auto",
            "numResults": results_count,
            "contents": {"highlights": True},
        }
        parsed, _ = self._post("/search", payload, WebSearchError)
        return parse_search_results(parsed)

    def read(
        self, urls: Iterable[str], max_chars: int = 8000
    ) -> list[PageText]:
        """Read pages via Exa /contents. Never raises for fetch failures:
        each requested URL yields a :class:`PageText` whose ``error`` field
        describes the failure (bad URL, Exa status error, HTTP failure).
        Raises :class:`WebError` only when no API key is configured.
        """
        requested = [u.strip() for u in urls if u and u.strip()]
        pages: dict[str, PageText] = {}
        valid: list[str] = []
        for url in requested:
            try:
                valid.append(validate_url(url))
            except WebFetchError as exc:
                pages[url] = PageText(url=url, error=str(exc))
        if not requested:
            return []
        if not valid:
            return [pages[url] for url in requested]
        self._require_key()
        # Current /contents schema: top-level "text" options. (The legacy
        # nested "contents": {"text": ...} shape is accepted but ignores
        # maxCharacters, returning the full page text.)
        payload: dict = {
            "urls": valid,
            "text": {"maxCharacters": max(1, int(max_chars))},
        }
        try:
            parsed, attempts = self._post("/contents", payload, WebFetchError)
        except WebFetchError as exc:
            for url in valid:
                pages[url] = PageText(url=url, error=str(exc), attempts=exc.attempts)
            return [pages[url] for url in requested]

        by_url: dict[str, dict] = {}
        for item in parsed.get("results") or []:
            if isinstance(item, dict) and isinstance(item.get("url"), str):
                by_url[item["url"]] = item
        status_errors: dict[str, str] = {}
        for status in parsed.get("statuses") or []:
            if not isinstance(status, dict) or status.get("status") != "error":
                continue
            sid = status.get("id")
            if not isinstance(sid, str):
                continue
            detail = ""
            err = status.get("error")
            if isinstance(err, dict):
                code = err.get("httpStatusCode")
                tag = err.get("tag")
                parts = [str(p) for p in (tag, f"HTTP {code}" if code else "") if p]
                detail = " ".join(parts)
            status_errors[sid] = detail or "Exa could not read this page"

        for url in valid:
            if url in status_errors:
                pages[url] = PageText(
                    url=url, error=status_errors[url], attempts=attempts
                )
                continue
            item = by_url.get(url)
            if item is None:
                pages[url] = PageText(
                    url=url,
                    error="Exa returned no content for this URL",
                    attempts=attempts,
                )
                continue
            text = item.get("text")
            if not (isinstance(text, str) and text.strip()):
                text = _snippet_from_result(item)
            title = item.get("title") if isinstance(item.get("title"), str) else ""
            pages[url] = PageText(
                url=url, title=title.strip(), text=text.strip(), attempts=attempts
            )
        return [pages[url] for url in requested]

    def fetch_page_text(self, url: str, max_chars: int = 8000) -> PageText:
        """Read a single URL; failures come back as ``PageText(error=...)``."""
        return self.read([url], max_chars=max_chars)[0]

    # Alias matching the Exa endpoint name.
    def get_contents(
        self, urls: Iterable[str], max_chars: int = 8000
    ) -> list[PageText]:
        return self.read(urls, max_chars=max_chars)


# --------------------------------------------------------------------------
# Module-level convenience wrappers
# --------------------------------------------------------------------------


def search_exa(
    query: str, max_results: int = 5, client: ExaClient | None = None
) -> list[SearchResult]:
    """Search via Exa, creating a client from the environment if needed."""
    return (client or ExaClient()).search(query, max_results=max_results)


# Shorter alias; the chatbot's /search command is provider-agnostic in name.
search_web = search_exa


def fetch_page_text(
    url: str, max_chars: int = 8000, client: ExaClient | None = None
) -> PageText:
    """Read one URL via Exa; failures come back as ``PageText(error=...)``."""
    return (client or ExaClient()).fetch_page_text(url, max_chars=max_chars)


read_url = fetch_page_text
