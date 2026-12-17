"""
test_citations.py — Tests for citation contract enforcement, prompt assembly, and intent routing.
"""

import pytest
from types import SimpleNamespace
from unittest.mock import MagicMock
import config
import chat_llm
from prompt_builder import build_qa_prompt, SYSTEM_PROMPT
from intent_router import classify_intent, Intent
from api import ChatRequest, extract_citations_from_text


def test_prompt_builder_enforces_citations():
    parent_chunks = [
        {
            "parent_id": "p1",
            "source_doc": "Python-for-Data-Analysis.pdf",
            "page_str": "p.45",
            "section": "DataFrames",
            "text": "A DataFrame represents a rectangular table of data containing an ordered collection of columns.",
        }
    ]
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    prompt = build_qa_prompt("What is a DataFrame?", parent_chunks, history)

    # Assert citation rules are embedded
    assert "cite every claim as [filename, p.X]" in prompt
    assert "[Python-for-Data-Analysis.pdf, p.45, DataFrames]" in prompt
    assert "A DataFrame represents a rectangular table" in prompt
    assert "User: Hi" in prompt


def test_citation_extraction_regex():
    sample_text = (
        "Pandas introduces the DataFrame object for 2D tabular data [Python-for-Data-Analysis.pdf, p.45]. "
        "Additionally, Series handles 1D arrays [Python-for-Data-Analysis.pdf, p.42-43, Chapter 5]."
    )
    citations = extract_citations_from_text(sample_text)
    assert len(citations) == 2
    assert citations[0].source_doc == "Python-for-Data-Analysis.pdf"
    assert citations[0].page_str == "p.45"
    assert citations[1].page_str == "p.42-43"
    assert citations[1].section == "Chapter 5"


def test_intent_router():
    # Summarize intents
    assert classify_intent("Summarize this document for me") == Intent.SUMMARIZE
    assert classify_intent("Give me an overview of the report") == Intent.SUMMARIZE
    assert classify_intent("TLDR of Python for Data Analysis") == Intent.SUMMARIZE
    assert classify_intent("What is this document about?") == Intent.SUMMARIZE
    assert classify_intent("Key takeaways from the book") == Intent.SUMMARIZE

    # Specific Q&A intents
    assert classify_intent("What is a DataFrame?") == Intent.QUESTION
    assert (
        classify_intent("How does groupby aggregation work in Pandas?")
        == Intent.QUESTION
    )
    assert classify_intent("What parameters does read_csv accept?") == Intent.QUESTION


def test_byok_missing_api_key_returns_guidance(monkeypatch):
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    res = chat_llm.generate_chat_response("Hello")
    assert "Google Gemini API Key is missing" in res


def test_byok_uses_caller_api_key_over_env(monkeypatch):
    monkeypatch.setattr(config, "GOOGLE_API_KEY", "")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    configured_keys = []
    fake_model = MagicMock()
    fake_model.generate_content.return_value = MagicMock(text="Answer [doc.pdf, p.1]")

    monkeypatch.setattr(
        chat_llm.genai,
        "configure",
        lambda api_key=None, **kwargs: configured_keys.append(api_key),
    )
    monkeypatch.setattr(
        chat_llm.genai,
        "list_models",
        lambda: [
            SimpleNamespace(
                name="models/gemini-3.6-flash",
                supported_generation_methods=["generateContent"],
            )
        ],
    )
    monkeypatch.setattr(chat_llm.genai, "GenerativeModel", lambda **kwargs: fake_model)

    res = chat_llm.generate_chat_response("Hello", api_key="user-byok-test-key")
    assert res == "Answer [doc.pdf, p.1]"
    assert "user-byok-test-key" in configured_keys


def test_chat_request_accepts_optional_api_key():
    req_default = ChatRequest(message="Hi")
    assert req_default.api_key is None
    req_byok = ChatRequest(message="Hi", api_key="test-key")
    assert req_byok.api_key == "test-key"
