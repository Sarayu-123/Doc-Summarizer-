"""
run_ingest.py — CLI entry point to run the offline document ingestion pipeline.
Orchestrates:
  ingest.py -> chunker.py -> embeddings.py -> vector_store.py + bm25_index.py + parent_mapper.py
"""

import sys
import time
from pathlib import Path
import config
from ingest import load_documents
from chunker import build_parent_chunks, build_child_chunks
from embeddings import get_embeddings_batch
from vector_store import add_chunks_to_vector_store
from bm25_index import bm25_index
from parent_mapper import parent_mapper


def run_pipeline():
    start_time = time.time()
    print("==================================================")
    print("Starting Doc-Summarizer Ingestion Pipeline")
    print(f"Source Directory: {config.DOCS_DIR}")
    print("==================================================")

    # 1. Document Extraction (parallel PDF page extraction)
    t0 = time.time()
    print("\n[Step 1/5] Extracting documents (PDF/DOCX) in parallel...")
    pages_data = load_documents(config.DOCS_DIR)
    if not pages_data:
        print("No documents found or extraction yielded 0 pages. Exiting.")
        sys.exit(1)
    print(f"  -> Extracted {len(pages_data)} pages/sections in {time.time()-t0:.1f}s")

    # 2. Parent chunking (sequential — ordering matters)
    t0 = time.time()
    print("\n[Step 2/5] Creating structure-aware parent chunks...")
    parents = build_parent_chunks(pages_data)
    print(
        f"  -> Created {len(parents)} parent chunks (~{config.PARENT_CHUNK_TOKENS} tokens) in {time.time()-t0:.1f}s"
    )

    # 3. Child chunking (parallel threads)
    t0 = time.time()
    print("\n[Step 3/5] Splitting parent chunks into child chunks (parallel)...")
    child_chunks, parent_map = build_child_chunks(parents)
    print(
        f"  -> Created {len(child_chunks)} child chunks (~{config.CHILD_CHUNK_TOKENS} tokens) in {time.time()-t0:.1f}s"
    )

    # 4. Persist Parent Map
    t0 = time.time()
    print("\n[Step 4/6] Persisting parent chunks map...")
    parent_mapper.save(parent_map, child_chunks)
    print(f"  -> Saved parent map to {config.PARENT_MAP_PATH} in {time.time()-t0:.1f}s")

    # 5. Build and Persist BM25 Index
    t0 = time.time()
    print("\n[Step 5/6] Building in-process BM25 keyword index...")
    bm25_index.build(child_chunks)
    bm25_index.save()
    print(f"  -> Saved BM25 index to {config.BM25_INDEX_PATH} in {time.time()-t0:.1f}s")

    # 6. Embed and Index Child Chunks in Chroma
    t0 = time.time()
    print(
        f"\n[Step 6/6] Generating embeddings ('{config.EMBED_MODEL}') & indexing Chroma..."
    )
    texts_to_embed = [c["text"] for c in child_chunks]
    print(f"   Embedding {len(texts_to_embed)} chunks (batch_size=128)...")
    try:
        embeddings = get_embeddings_batch(texts_to_embed)
        print("   Adding chunks and dense vectors to Chroma...")
        add_chunks_to_vector_store(child_chunks, embeddings)
        print(f"  -> Vector store indexed in {time.time()-t0:.1f}s")
    except Exception as e:
        print(f"  WARNING: Embedding/Vector store step failed: {e}")

    elapsed = time.time() - start_time
    print("\n==================================================")
    print(f"Ingestion Complete in {elapsed:.1f} seconds!")
    print("==================================================")


if __name__ == "__main__":
    run_pipeline()
