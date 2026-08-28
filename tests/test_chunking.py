"""
test_chunking.py — TBV unit tests for structure-aware parent/child chunking.
Verifies chunk bounds, token counts, metadata prefixes, and parent_id relationships.
"""

import pytest
from chunker import (
    build_parent_chunks,
    build_child_chunks,
    count_tokens,
    split_text_by_tokens,
)
import config


@pytest.fixture
def sample_pages():
    return [
        {
            "source_doc": "Python-for-Data-Analysis.pdf",
            "page_num": 1,
            "section_hint": "Chapter 1: Preliminaries",
            "raw_text": "Python is a modern high-level language used for data science and analysis. "
            * 30,
            "tables": [],
        },
        {
            "source_doc": "Python-for-Data-Analysis.pdf",
            "page_num": 2,
            "section_hint": "Chapter 1: Preliminaries",
            "raw_text": "Essential Python libraries include NumPy, Pandas, Matplotlib, and SciPy. "
            * 40,
            "tables": [
                "| Library | Purpose |\n| --- | --- |\n| Pandas | DataFrames |\n| NumPy | Arrays |"
            ],
        },
        {
            "source_doc": "Python-for-Data-Analysis.pdf",
            "page_num": 3,
            "section_hint": "Chapter 2: Essential NumPy",
            "raw_text": "The NumPy ndarray is a fast and flexible container for large datasets in Python. "
            * 35,
            "tables": [],
        },
    ]


def test_parent_chunking_bounds(sample_pages):
    parents = build_parent_chunks(sample_pages)
    assert len(parents) > 0
    for p in parents:
        assert p["token_count"] <= config.PARENT_CHUNK_TOKENS * 1.5
        assert "parent_id" in p
        assert p["source_doc"] == "Python-for-Data-Analysis.pdf"
        assert p["start_page"] <= p["end_page"]


def test_child_chunking_and_static_prefix(sample_pages):
    parents = build_parent_chunks(sample_pages)
    child_chunks, parent_map = build_child_chunks(parents)

    assert len(child_chunks) >= len(parents)

    for child in child_chunks:
        # Check parent mapping linkage
        assert child["parent_id"] in parent_map
        assert parent_map[child["parent_id"]]["parent_id"] == child["parent_id"]

        # Check static metadata prefix format
        prefix = child["metadata_prefix"]
        assert prefix.startswith("[Python-for-Data-Analysis.pdf,")
        assert prefix in child["text"]
        assert child["text"].startswith(prefix)

        # Check token bounds (child + prefix)
        assert child["token_count"] <= (config.CHILD_CHUNK_TOKENS + 50)


def test_split_text_by_tokens_overlap():
    text = "Word " * 200
    chunks = split_text_by_tokens(text, max_tokens=50, overlap_tokens=10)
    assert len(chunks) > 1
    for chunk in chunks:
        assert count_tokens(chunk) <= 50
