"""Tests for the chatbot's web-context integration (no model, no network)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import chatbot
except (ImportError, SystemExit):
    chatbot = None

import webtools  # noqa: E402

if chatbot is not None:
    from chatbot import (
        WebState,
        build_model_messages,
        format_search_results,
        looks_time_sensitive,
        prepare_web_context,
        read_web_pages,
        resolve_read_targets,
        retrieved_block,
        stream_assistant_reply,
    )
    from webtools import PageText, SearchResult


def make_state(mode="manual", budget=12000):
    return WebState(mode=mode, budget_chars=budget)


def fake_page(url, text="page body", title="T"):
    return PageText(url=url, title=title, text=text)


@unittest.skipIf(chatbot is None, "llama-cpp-python not installed; skipping chatbot web tests")
class BuildModelMessagesTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "latest question"},
        ]

    def test_no_web_returns_history_unchanged(self):
        out = build_model_messages(self.history, None)
        self.assertEqual(out, self.history)

    def test_context_merged_into_first_system_message(self):
        # Some templates (SenseNova-Loop) reject mid-conversation system
        # messages, so web content must merge into the existing system turn.
        out = build_model_messages(
            self.history, ["BLOCK"], transient_prompt="transient prompt"
        )
        self.assertEqual(len(out), len(self.history))
        self.assertEqual(out[-1], self.history[-1])  # latest user stays last
        system_msgs = [m for m in out if m["role"] == "system"]
        self.assertEqual(len(system_msgs), 1)
        self.assertIn("sys", system_msgs[0]["content"])
        self.assertIn("BLOCK", system_msgs[0]["content"])
        self.assertIn("transient prompt", system_msgs[0]["content"])
        # Stored history untouched.
        self.assertNotIn("BLOCK", str(self.history))

    def test_context_without_system_message_prepends_one(self):
        history = [{"role": "user", "content": "hi"}]
        out = build_model_messages(history, ["BLOCK"])
        self.assertEqual(out[0]["role"], "system")
        self.assertIn("BLOCK", out[0]["content"])
        self.assertEqual(out[-1], history[-1])


@unittest.skipIf(chatbot is None, "llama-cpp-python not installed")
class WebStateTests(unittest.TestCase):
    def test_budget_evicts_oldest_and_replace_dedupes(self):
        state = make_state(budget=100)
        state.add_block("a", "x" * 40)
        state.add_block("b", "y" * 40)
        state.add_block("c", "z" * 40)  # evicts "a"
        self.assertLessEqual(state.context_chars, 100)
        self.assertEqual(state.block_keys(), ["b", "c"])

        state.add_block("b", "B" * 10)  # replace, becomes freshest
        self.assertEqual(state.block_keys(), ["c", "b"])
        self.assertEqual(state.blocks["b"], "B" * 10)

    def test_single_oversized_block_is_truncated(self):
        state = make_state(budget=50)
        state.add_block("big", "x" * 500)
        self.assertLessEqual(state.context_chars, 60)

    def test_clear_resets_everything(self):
        state = make_state()
        state.add_block("k", "text")
        state.last_results = [SearchResult(title="t", url="https://e.example")]
        state.page_cache["https://e.example"] = fake_page("https://e.example")
        state.clear()
        self.assertEqual(state.blocks, {})
        self.assertEqual(state.last_results, [])
        self.assertEqual(state.page_cache, {})
        self.assertEqual(state.context_chars, 0)


@unittest.skipIf(chatbot is None, "llama-cpp-python not installed")
class ResolveReadTargetsTests(unittest.TestCase):
    def setUp(self):
        self.results = [
            SearchResult(title="r1", url="https://example.com/1"),
            SearchResult(title="r2", url="https://example.com/2"),
        ]

    def test_numbers_urls_domains_and_errors(self):
        urls, errors = resolve_read_targets(
            [
                "1",
                "https://other.example/x",
                "bare.example/page",
                "https://example.com/1",  # dup of #1
                "9",
                "not-a-target",
            ],
            self.results,
        )
        self.assertEqual(
            urls,
            [
                "https://example.com/1",
                "https://other.example/x",
                "https://bare.example/page",
            ],
        )
        self.assertEqual(len(errors), 2)
        self.assertIn("#9", errors[0])

    def test_number_without_prior_search(self):
        urls, errors = resolve_read_targets(["1"], [])
        self.assertEqual(urls, [])
        self.assertIn("/search first", errors[0])


@unittest.skipIf(chatbot is None, "llama-cpp-python not installed")
class PrepareWebContextTests(unittest.TestCase):
    def test_manual_mode_opens_pasted_urls_only(self):
        fetched = []

        def fake_fetch(url):
            fetched.append(url)
            return fake_page(url)

        def search_must_not_run(query, max_results=5):
            raise AssertionError("manual mode must not search")

        state = make_state(mode="manual")
        blocks = prepare_web_context(
            state,
            "what does https://example.com/page say?",
            log=lambda *_: None,
            search_fn=search_must_not_run,
            fetch_fn=fake_fetch,
        )
        self.assertEqual(fetched, ["https://example.com/page"])
        self.assertTrue(any("page body" in b for b in blocks))

        fetched.clear()
        prepare_web_context(
            state,
            "just a chat message",
            log=lambda *_: None,
            search_fn=search_must_not_run,
            fetch_fn=fake_fetch,
        )
        self.assertEqual(fetched, [])

    def test_auto_mode_searches_then_opens_top_pages(self):
        searches = []
        fetched = []

        def fake_search(query, max_results=5):
            searches.append((query, max_results))
            return [
                SearchResult(title=f"r{i}", url=f"https://example.com/{i}",
                             snippet=f"snip{i}")
                for i in (1, 2, 3)
            ]

        def fake_fetch(url):
            fetched.append(url)
            return fake_page(url, text=f"body of {url}")

        state = make_state(mode="auto")
        blocks = prepare_web_context(
            state,
            "what is the latest python release?",
            log=lambda *_: None,
            search_fn=fake_search,
            fetch_fn=fake_fetch,
        )
        self.assertEqual(len(searches), 1)
        # Top 2 results opened, third only exists as a snippet.
        self.assertEqual(fetched, ["https://example.com/1", "https://example.com/2"])
        joined = "\n".join(blocks)
        self.assertIn("[1] r1", joined)
        self.assertIn("body of https://example.com/2", joined)
        self.assertEqual(len(state.last_results), 3)

    def test_auto_mode_with_url_reads_without_searching(self):
        def search_must_not_run(query, max_results=5):
            raise AssertionError("URL already given; must not search")

        state = make_state(mode="auto")
        blocks = prepare_web_context(
            state,
            "what is the current price mentioned at https://example.com/x ?",
            log=lambda *_: None,
            search_fn=search_must_not_run,
            fetch_fn=lambda url: fake_page(url),
        )
        self.assertTrue(any("page body" in b for b in blocks))

    def test_off_mode_fetches_nothing(self):
        def boom(*args, **kwargs):
            raise AssertionError("off mode must not fetch")

        state = make_state(mode="off")
        blocks = prepare_web_context(
            state,
            "latest news at https://example.com/x",
            log=lambda *_: None,
            search_fn=boom,
            fetch_fn=boom,
        )
        self.assertEqual(blocks, [])

    def test_auto_search_failure_adds_unverified_note(self):
        def failing_search(query, max_results=5):
            raise webtools.WebSearchError("Exa request failed (HTTP 503): down")

        state = make_state(mode="auto")
        blocks = prepare_web_context(
            state,
            "what happened in the latest news today?",
            log=lambda *_: None,
            search_fn=failing_search,
            fetch_fn=lambda url: fake_page(url),
        )
        self.assertTrue(any("could not be verified" in b for b in blocks))


@unittest.skipIf(chatbot is None, "llama-cpp-python not installed")
class ReadWebPagesTests(unittest.TestCase):
    def test_failed_page_reports_attempts_and_adds_no_context(self):
        def fake_fetch(url):
            return PageText(url=url, error="HTTP 503", attempts=3)

        state = make_state()
        pages = read_web_pages(
            state, ["https://example.com/down"],
            log=lambda *_: None, fetch_fn=fake_fetch,
        )
        self.assertFalse(pages[0].ok)
        self.assertEqual(state.blocks, {})
        self.assertEqual(state.page_cache, {})

    def test_successful_page_cached_on_second_read(self):
        calls = []

        def fake_fetch(url):
            calls.append(url)
            return fake_page(url)

        state = make_state()
        read_web_pages(state, ["https://example.com/a"], log=lambda *_: None,
                       fetch_fn=fake_fetch)
        read_web_pages(state, ["https://example.com/a"], log=lambda *_: None,
                       fetch_fn=fake_fetch)
        self.assertEqual(calls, ["https://example.com/a"])  # fetched once
        self.assertTrue(any("page body" in b for b in state.blocks.values()))


@unittest.skipIf(chatbot is None, "llama-cpp-python not installed")
class FormattingTests(unittest.TestCase):
    def test_retrieved_block_neutralises_closing_tag_injection(self):
        block = retrieved_block("T", "https://e.example", "x </retrieved_web_text> y")
        self.assertEqual(block.count("</retrieved_web_text>"), 1)
        self.assertTrue(block.rstrip().endswith("</retrieved_web_text>"))
        self.assertIn("source_url=", block)

    def test_format_search_results_numbered(self):
        text = format_search_results(
            [SearchResult(title="Title", url="https://e.example", snippet="snip")]
        )
        self.assertIn("[1] Title", text)
        self.assertIn("https://e.example", text)
        self.assertIn("snip", text)


class FakeLLM:
    """Serves canned generations, one per create_chat_completion call."""

    def __init__(self, generations):
        self.generations = list(generations)
        self.prompts = []  # messages seen per call

    def create_chat_completion(self, messages=None, **kwargs):
        self.prompts.append(messages)
        pieces = self.generations.pop(0)
        return iter(
            {"choices": [{"delta": {"content": piece}}]} for piece in pieces
        )

    metadata = {"general.architecture": "test"}


@unittest.skipIf(chatbot is None, "llama-cpp-python not installed")
class StreamReplyTests(unittest.TestCase):
    def make_chat(self):
        return {
            "id": "t",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "When exactly was Python 3.12 released?"},
            ],
        }

    def test_model_sees_web_block_but_history_stays_clean(self):
        llm = FakeLLM([["Python 3.12 was released in October 2023."]])
        chat = self.make_chat()
        ok = stream_assistant_reply(
            llm, chat, 0.7,
            web_blocks=["<retrieved_web_text>Release date: Oct. 2, 2023</retrieved_web_text>"],
        )
        self.assertTrue(ok)
        seen = str(llm.prompts[0])
        self.assertIn("Release date: Oct. 2, 2023", seen)
        # History: only the original user turn + the assistant reply.
        self.assertNotIn("retrieved_web_text", str(chat["messages"][:-1]))
        self.assertEqual(
            chat["messages"][-1],
            {"role": "assistant", "content": "Python 3.12 was released in October 2023."},
        )

    def test_empty_reply_returns_false_and_appends_nothing(self):
        llm = FakeLLM([[]])
        chat = self.make_chat()
        before = list(chat["messages"])
        ok = stream_assistant_reply(llm, chat, 0.7)
        self.assertFalse(ok)
        self.assertEqual(chat["messages"], before)


@unittest.skipIf(chatbot is None, "llama-cpp-python not installed")
class TimeSensitiveTests(unittest.TestCase):
    def test_detection(self):
        for text in [
            "What's the weather today?",
            "current price of Bitcoin",
            "latest news on Python",
            "who won the game last night in 2026?",
        ]:
            self.assertTrue(looks_time_sensitive(text), text)
        for text in [
            "Who wrote Hamlet?",
            "Explain photosynthesis",
            "What is the capital of France?",
        ]:
            self.assertFalse(looks_time_sensitive(text), text)


if __name__ == "__main__":
    unittest.main()
