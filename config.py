"""
config.py — single source of truth for all tunable parameters.
No logic lives here. Every other module imports from this file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "Docs"
DATA_DIR = BASE_DIR / "data"  # persisted artefacts (BM25 index, parent map)
DATA_DIR.mkdir(exist_ok=True)

BM25_INDEX_PATH = DATA_DIR / "bm25_index.pkl"
PARENT_MAP_PATH = DATA_DIR / "parent_map.json"

# ── Models ─────────────────────────────────────────────────────────────────────
# Fast in-process local embedding model (~33M params, 10x faster on CPU)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHAT_MODEL = "gemini-3.6-flash"  # free Gemini tier via GOOGLE_API_KEY
RERANKER_MODEL = "BAAI/bge-reranker-base"  # cross-encoder reranker

# ── Chunking ───────────────────────────────────────────────────────────────────
PARENT_CHUNK_TOKENS = 800  # ~700-1000 per architecture spec
CHILD_CHUNK_TOKENS = 175  # ~150-200 per architecture spec
CHILD_OVERLAP_TOKENS = 20  # slight overlap to avoid context breaks at boundaries

# ── Retrieval ──────────────────────────────────────────────────────────────────
DENSE_TOP_K = 25  # dense vector candidates before rerank
BM25_TOP_K = 25  # BM25 keyword candidates before rerank
RERANK_TOP_K = 5  # final chunks passed to LLM after cross-encoder rerank

# ── Service endpoints ──────────────────────────────────────────────────────────
# Inside Docker Compose, services resolve by container name.
# Outside Docker (local dev), override via environment variables.
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
RERANKER_URL = os.getenv("RERANKER_URL", "http://localhost:8001")

CHROMA_COLLECTION = "doc_chunks"

# ── LLM ────────────────────────────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
LLM_TEMPERATURE = 0.1  # low temp for factual citation-following
LLM_MAX_OUTPUT_TOKENS = 2048

# ── Summarizer ─────────────────────────────────────────────────────────────────
SUMMARIZER_BATCH_SIZE = 8  # parent chunks per map step
