"""
bm25_index.py — In-process BM25Okapi keyword index.
Single Responsibility: Build, persist, and query keyword-based inverted index over child chunks.
Must NOT contain: vector logic, hybrid fusion, reranking.
"""

from typing import List, Dict, Any, Optional
import pickle
import re
from rank_bm25 import BM25Okapi
import config


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric terms for BM25 matching."""
    return re.findall(r"\b\w+\b", text.lower())


class BM25Index:
    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.chunk_records: List[Dict[str, Any]] = []

    def build(self, chunks: List[Dict[str, Any]]) -> None:
        """Build BM25 index from child chunk records."""
        self.chunk_records = chunks
        corpus = [tokenize(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def save(self, file_path=config.BM25_INDEX_PATH) -> None:
        """Persist BM25 index and chunk records to disk."""
        with open(file_path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunk_records": self.chunk_records}, f)

    def load(self, file_path=config.BM25_INDEX_PATH) -> bool:
        """Load BM25 index and chunk records from disk."""
        if not file_path.exists():
            return False
        try:
            with open(file_path, "rb") as f:
                data = pickle.load(f)
                self.bm25 = data["bm25"]
                self.chunk_records = data["chunk_records"]
            return True
        except Exception as e:
            print(f"Failed to load BM25 index from {file_path}: {e}")
            return False

    def query(
        self,
        query_text: str,
        top_k: int = config.BM25_TOP_K,
        doc_filter: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute BM25 keyword query.
        Returns: List of {child_id, text, metadata, score}
        """
        if not self.bm25 or not self.chunk_records:
            # Try to load if not initialized
            if not self.load():
                return []

        tokenized_query = tokenize(query_text)
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        # Pair each record with its score
        scored_records = []
        for idx, score in enumerate(scores):
            if score <= 0.0:
                continue
            rec = self.chunk_records[idx]
            if doc_filter and rec.get("source_doc") != doc_filter:
                continue
            scored_records.append(
                {
                    "child_id": rec["child_id"],
                    "text": rec["text"],
                    "metadata": {
                        "child_id": rec["child_id"],
                        "parent_id": rec["parent_id"],
                        "source_doc": rec["source_doc"],
                        "start_page": rec["start_page"],
                        "end_page": rec["end_page"],
                        "page_str": rec["page_str"],
                        "section": rec["section"],
                    },
                    "score": float(score),
                }
            )

        # Sort descending by score
        scored_records.sort(key=lambda x: x["score"], reverse=True)
        return scored_records[:top_k]


# Global singleton instance for easy in-process access
bm25_index = BM25Index()
