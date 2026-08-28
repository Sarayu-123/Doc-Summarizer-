"""
test_retrieval_eval.py — 12 Ground-Truth Evaluation Pairs from Python-for-Data-Analysis.
Verifies keyword matching, BM25 indexing, hybrid fusion, and parent mapping.
"""

import pytest
from bm25_index import BM25Index
from hybrid_retriever import reciprocal_rank_fusion
from parent_mapper import ParentMapper

# 12 Ground-Truth Evaluation Pairs representing key data analysis concepts
EVAL_PAIRS = [
    {
        "id": 1,
        "query": "What is an ndarray in NumPy?",
        "expected_keywords": ["ndarray", "numpy", "array"],
        "section": "NumPy Basics",
    },
    {
        "id": 2,
        "query": "What is a DataFrame in Pandas?",
        "expected_keywords": ["dataframe", "pandas", "columns", "table"],
        "section": "Pandas Data Structures",
    },
    {
        "id": 3,
        "query": "How does Series differ from DataFrame?",
        "expected_keywords": ["series", "dataframe", "1d", "one-dimensional"],
        "section": "Pandas Data Structures",
    },
    {
        "id": 4,
        "query": "What is boolean indexing in arrays?",
        "expected_keywords": ["boolean", "indexing", "condition", "mask"],
        "section": "NumPy Indexing",
    },
    {
        "id": 5,
        "query": "How does the groupby operation work?",
        "expected_keywords": ["groupby", "split", "apply", "combine"],
        "section": "Data Aggregation",
    },
    {
        "id": 6,
        "query": "How do you read CSV files with pandas?",
        "expected_keywords": ["read_csv", "csv", "delimiter", "parse"],
        "section": "Data Loading",
    },
    {
        "id": 7,
        "query": "How are missing values represented and handled?",
        "expected_keywords": ["nan", "null", "dropna", "fillna"],
        "section": "Data Cleaning",
    },
    {
        "id": 8,
        "query": "What is pivot table in pandas?",
        "expected_keywords": ["pivot_table", "pivot", "aggregation", "index"],
        "section": "Reshaping and Pivot",
    },
    {
        "id": 9,
        "query": "How do you merge and join datasets on keys?",
        "expected_keywords": ["merge", "join", "inner", "outer", "key"],
        "section": "Data Wrangling",
    },
    {
        "id": 10,
        "query": "What is vectorization in NumPy?",
        "expected_keywords": ["vectorization", "vectorized", "loops", "speed"],
        "section": "NumPy Computations",
    },
    {
        "id": 11,
        "query": "How does matplotlib plot data?",
        "expected_keywords": ["matplotlib", "pyplot", "figure", "plot"],
        "section": "Plotting and Visualization",
    },
    {
        "id": 12,
        "query": "What is a DatetimeIndex in time series?",
        "expected_keywords": ["datetimeindex", "timestamp", "timeseries", "date_range"],
        "section": "Time Series",
    },
]


@pytest.fixture
def mock_indexed_corpus():
    """Create a synthetic corpus matching the 12 evaluation pairs."""
    chunks = []
    parents = {}
    for item in EVAL_PAIRS:
        pid = f"parent_{item['id']}"
        cid = f"parent_{item['id']}_child_0"

        full_text = (
            f"[{item['section']}, p.{item['id'] * 10}]: "
            + " ".join(item["expected_keywords"]) * 5
            + " detailed explanation text."
        )

        parents[pid] = {
            "parent_id": pid,
            "source_doc": "Python-for-Data-Analysis.pdf",
            "start_page": item["id"] * 10,
            "end_page": item["id"] * 10 + 2,
            "section": item["section"],
            "text": full_text,
        }
        chunks.append(
            {
                "child_id": cid,
                "parent_id": pid,
                "text": full_text,
                "source_doc": "Python-for-Data-Analysis.pdf",
                "start_page": item["id"] * 10,
                "end_page": item["id"] * 10 + 2,
                "page_str": f"p.{item['id'] * 10}",
                "section": item["section"],
            }
        )
    return chunks, parents


def test_bm25_ground_truth_retrieval(mock_indexed_corpus):
    chunks, _ = mock_indexed_corpus
    bm25 = BM25Index()
    bm25.build(chunks)

    # Test all 12 queries return the expected child in top-3
    hits = 0
    for item in EVAL_PAIRS:
        expected_cid = f"parent_{item['id']}_child_0"
        results = bm25.query(item["query"], top_k=3)
        result_cids = [r["child_id"] for r in results]
        if expected_cid in result_cids:
            hits += 1

    hit_rate = hits / len(EVAL_PAIRS)
    assert hit_rate >= 0.85, f"BM25 Hit rate {hit_rate:.2f} is below 85%"


def test_rrf_fusion():
    dense = [{"child_id": "c1"}, {"child_id": "c2"}, {"child_id": "c3"}]
    bm25 = [{"child_id": "c2"}, {"child_id": "c4"}, {"child_id": "c1"}]

    fused = reciprocal_rank_fusion(dense, bm25)

    # c2 and c1 appeared in both lists, so they should be ranked higher than c3 and c4
    top_cids = [f["child_id"] for f in fused[:2]]
    assert "c1" in top_cids
    assert "c2" in top_cids


def test_parent_mapper_lookup(mock_indexed_corpus):
    chunks, parents = mock_indexed_corpus
    mapper = ParentMapper()
    mapper._parent_map = parents
    mapper._child_to_parent = {c["child_id"]: c["parent_id"] for c in chunks}

    # Verify lookup from child_id -> parent object
    parent = mapper.get_parent_by_child_id("parent_2_child_0")
    assert parent is not None
    assert parent["parent_id"] == "parent_2"
    assert parent["section"] == "Pandas Data Structures"
