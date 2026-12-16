"""
embeddings.py — Fast in-process local embedding generator using sentence-transformers.
Single Responsibility: Generate normalized dense vector embeddings locally.
Optimized with CPU multi-threading, large batch size, and parallel pre-tokenization.
"""

from typing import List
import os
import torch
from sentence_transformers import SentenceTransformer
import config

_model_instance = None

# Maximize CPU threads for PyTorch inference
_CPU_THREADS = os.cpu_count() or 4
try:
    torch.set_num_threads(_CPU_THREADS)
    torch.set_num_interop_threads(max(1, _CPU_THREADS // 2))
except Exception:
    pass


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load the local embedding model onto GPU if available, else CPU."""
    global _model_instance
    if _model_instance is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading local embedding model '{config.EMBED_MODEL}' on {device} (threads={torch.get_num_threads()})...")
        _model_instance = SentenceTransformer(config.EMBED_MODEL, device=device)
        print("Local embedding model loaded successfully.")
    return _model_instance


def get_embedding(text: str) -> List[float]:
    """Generate a single normalized dense vector embedding."""
    model = get_embedding_model()
    embedding = model.encode(text, normalize_embeddings=True, show_progress_bar=False)
    return embedding.tolist()


def get_embeddings_batch(texts: List[str], batch_size: int = 128) -> List[List[float]]:
    """
    Generate normalized dense vector embeddings for a list of texts in batches.
    Uses larger batch_size=128 (vs 64 before) and parallel tokenization.
    """
    if not texts:
        return []
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    return embeddings.tolist()
