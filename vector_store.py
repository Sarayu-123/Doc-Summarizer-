"""
vector_store.py — Chroma vector database wrapper.
Single Responsibility: Add child chunks to Chroma and execute dense similarity queries.
Must NOT contain: BM25, hybrid fusion logic, reranking.
"""

from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
import config


def get_chroma_client() -> chromadb.ClientAPI:
    """Connect to Chroma container or local persistent client."""
    try:
        client = chromadb.HttpClient(
            host=config.CHROMA_HOST,
            port=config.CHROMA_PORT,
            settings=Settings(allow_reset=True, anonymized_telemetry=False),
        )
        # Test connection
        client.heartbeat()
        return client
    except Exception:
        # Fallback to local persistent directory for local development without Docker
        chroma_local_path = str(config.DATA_DIR / "chroma_db")
        return chromadb.PersistentClient(path=chroma_local_path)


def get_or_create_collection(client: chromadb.ClientAPI) -> chromadb.Collection:
    """Retrieve or initialize the main document chunks collection."""
    return client.get_or_create_collection(
        name=config.CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"}
    )


def add_chunks_to_vector_store(
    chunks: List[Dict[str, Any]], embeddings: List[List[float]]
) -> None:
    """
    Store child chunks with their dense vector embeddings and metadata.
    """
    if not chunks or not embeddings:
        return

    client = get_chroma_client()
    collection = get_or_create_collection(client)

    ids = [chunk["child_id"] for chunk in chunks]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [
        {
            "child_id": chunk["child_id"],
            "parent_id": chunk["parent_id"],
            "source_doc": chunk["source_doc"],
            "start_page": chunk["start_page"],
            "end_page": chunk["end_page"],
            "page_str": chunk["page_str"],
            "section": chunk["section"],
        }
        for chunk in chunks
    ]

    # Insert in batches of 100 to avoid request size limits
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
            documents=documents[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )


def query_vector_store(
    query_embedding: List[float],
    top_k: int = config.DENSE_TOP_K,
    doc_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Execute dense cosine similarity query.
    Returns: List of {child_id, text, metadata, distance}
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    where = {"source_doc": doc_filter} if doc_filter else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    formatted_results = []
    if results and results["ids"] and results["ids"][0]:
        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        dists = (
            results["distances"][0]
            if "distances" in results and results["distances"]
            else [0.0] * len(ids)
        )

        for child_id, doc, meta, dist in zip(ids, docs, metas, dists):
            formatted_results.append(
                {
                    "child_id": child_id,
                    "text": doc,
                    "metadata": meta,
                    "distance": dist,
                    # Convert cosine distance to similarity score
                    "score": 1.0 - dist if dist is not None else 0.0,
                }
            )

    return formatted_results
