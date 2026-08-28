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
    print("🚀 Starting Doc-Summarizer Ingestion Pipeline")
    print(f"📁 Source Directory: {config.DOCS_DIR}")
    print("==================================================")

    # 1. Document Extraction
    print("\n[Step 1/5] Extracting documents (PDF/DOCX)...")
    pages_data = load_documents(config.DOCS_DIR)
    if not pages_data:
        print("❌ No documents found or extraction yielded 0 pages. Exiting.")
        sys.exit(1)
    print(f"✅ Extracted {len(pages_data)} pages/sections.")

    # 2. Structure-aware Parent & Child Chunking
    print("\n[Step 2/5] Creating structure-aware parent & child chunks...")
    parents = build_parent_chunks(pages_data)
    child_chunks, parent_map = build_child_chunks(parents)
    print(f"✅ Created {len(parents)} parent chunks (~{config.PARENT_CHUNK_TOKENS} tokens each)")
    print(f"✅ Created {len(child_chunks)} child chunks (~{config.CHILD_CHUNK_TOKENS} tokens each with static prefix)")

    # 3. Persist Parent Map
    print("\n[Step 3/5] Persisting parent chunks map...")
    parent_mapper.save(parent_map, child_chunks)
    print(f"✅ Saved parent map to {config.PARENT_MAP_PATH}")

    # 4. Build and Persist BM25 Index
    print("\n[Step 4/5] Building in-process BM25 keyword index...")
    bm25_index.build(child_chunks)
    bm25_index.save()
    print(f"✅ Saved BM25 index to {config.BM25_INDEX_PATH}")

    # 5. Embed and Index Child Chunks in Chroma Vector Store
    print(f"\n[Step 5/5] Generating in-process embeddings ('{config.EMBED_MODEL}') & indexing in Chroma...")
    texts_to_embed = [c["text"] for c in child_chunks]
    print(f"   Generating embeddings for {len(texts_to_embed)} chunks...")
    try:
        embeddings = get_embeddings_batch(texts_to_embed)
        print("   Adding chunks and dense vectors to Chroma...")
        add_chunks_to_vector_store(child_chunks, embeddings)
        print("✅ Vector store indexed successfully.")
    except Exception as e:
        print(f"⚠️ Warning: Embedding/Vector store step failed: {e}")

    elapsed = time.time() - start_time
    print("\n==================================================")
    print(f"🎉 Ingestion Complete in {elapsed:.2f} seconds!")
    print("==================================================")


if __name__ == "__main__":
    run_pipeline()
