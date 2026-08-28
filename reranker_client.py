"""
reranker_client.py — HTTP client for the Dockerized cross-encoder reranker microservice.
Single Responsibility: Submit candidates to reranker service and return top-k scored candidates.
Must NOT contain: retrieval logic, chunking, prompt construction.
"""

from typing import List, Dict, Any
import requests
import config


def rerank_candidates(
    query: str, candidates: List[Dict[str, Any]], top_k: int = config.RERANK_TOP_K
) -> List[Dict[str, Any]]:
    """
    Send retrieved candidates to the cross-encoder reranker microservice.
    Returns: top_k reranked candidates with 'rerank_score'.
    """
    if not candidates:
        return []

    payload = {
        "query": query,
        "candidates": [
            {"child_id": c["child_id"], "text": c["text"]} for c in candidates
        ],
        "top_k": top_k,
    }

    try:
        url = f"{config.RERANKER_URL}/rerank"
        response = requests.post(url, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        ranked_items = data.get("ranked", [])

        # Map scores back to candidate objects
        id_to_cand = {c["child_id"]: c for c in candidates}
        final_results = []
        for item in ranked_items:
            cid = item["child_id"]
            if cid in id_to_cand:
                cand = dict(id_to_cand[cid])
                cand["rerank_score"] = item["score"]
                final_results.append(cand)

        return final_results[:top_k]

    except Exception as e:
        print(
            f"Warning: Reranker service at {config.RERANKER_URL} unavailable ({e}). Falling back to top-{top_k} from hybrid retriever."
        )
        # Graceful fallback: return top_k candidates directly from hybrid retriever
        return candidates[:top_k]
