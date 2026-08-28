"""
hybrid_retriever.py — Merges dense Chroma and sparse BM25 candidate results.
Single Responsibility: Retrieve and fuse top candidates from vector store and BM25 index.
Must NOT contain: cross-encoder reranking, parent swap, prompt construction.
"""

from typing import List, Dict, Any, Optional
import config
from vector_store import query_vector_store
from bm25_index import bm25_index
from embeddings import get_embedding


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    bm25_results: List[Dict[str, Any]],
    rrf_k: int = 60,
) -> List[Dict[str, Any]]:
    """
    Combine two ranked result lists using Reciprocal Rank Fusion (RRF).
    score = sum(1 / (rrf_k + rank))
    """
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Dict[str, Any]] = {}

    # Score dense candidates
    for rank, item in enumerate(dense_results, start=1):
        cid = item["child_id"]
        doc_map[cid] = item
        scores[cid] = scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    # Score BM25 candidates
    for rank, item in enumerate(bm25_results, start=1):
        cid = item["child_id"]
        if cid not in doc_map:
            doc_map[cid] = item
        scores[cid] = scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    # Combine and sort by RRF score descending
    combined = []
    for cid, rrf_score in scores.items():
        candidate = dict(doc_map[cid])
        candidate["rrf_score"] = rrf_score
        combined.append(candidate)

    combined.sort(key=lambda x: x["rrf_score"], reverse=True)
    return combined


def hybrid_retrieve(
    query_text: str,
    dense_top_k: int = config.DENSE_TOP_K,
    bm25_top_k: int = config.BM25_TOP_K,
    doc_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Execute hybrid retrieval:
      1. Fetch BM25 candidates (top 20-30)
      2. Embed query and fetch Dense candidates from Chroma (top 20-30)
      3. Fuse via Reciprocal Rank Fusion (RRF) and deduplicate
    Returns merged candidate list ready for reranking.
    """
    # 1. BM25 Sparse Search
    bm25_hits = []
    try:
        bm25_hits = bm25_index.query(
            query_text, top_k=bm25_top_k, doc_filter=doc_filter
        )
    except Exception as e:
        print(f"Warning: BM25 query error: {e}")

    # 2. Dense Vector Search
    dense_hits = []
    try:
        query_emb = get_embedding(query_text)
        dense_hits = query_vector_store(
            query_emb, top_k=dense_top_k, doc_filter=doc_filter
        )
    except Exception as e:
        print(f"Warning: Dense retrieval error: {e}")

    # If dense is unavailable, fallback gracefully to BM25, and vice versa
    if not dense_hits and not bm25_hits:
        return []
    if not dense_hits:
        return bm25_hits
    if not bm25_hits:
        return dense_hits

    # 3. Fuse and Deduplicate
    merged = reciprocal_rank_fusion(dense_hits, bm25_hits)
    return merged
