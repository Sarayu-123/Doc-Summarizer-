"""
test_citations.py — Tests for citation contract enforcement, prompt assembly, and intent routing.
"""

import pytest
from prompt_builder import build_qa_prompt, SYSTEM_PROMPT
from intent_router import classify_intent, Intent
from api import extract_citations_from_text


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
