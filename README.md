# 📑 Doc-Summarizer — Data Analysis Document Chatbot (RAG)

A local-first, citation-enforced RAG chatbot designed specifically for structured data-analysis documents (reports, statistical summaries, methodology docs, and tables).

Every answer strictly cites `[filename, p.X]` and adheres to anti-hallucination contracts.

---

## 🏛️ Architecture Overview

```
[Docs/ (PDF/DOCX)] 
       │
       ▼ (ingest.py)
[pdfplumber / camelot Table Extraction]
       │
       ▼ (chunker.py)
[Parent Chunks (~800 tok) -> Child Chunks (~175 tok) + Static Prefix]
       │
       ├─────────────────────────────────┬────────────────────────────────┐
       ▼ (embeddings.py + vector_store.py)▼ (bm25_index.py)                ▼ (parent_mapper.py)
[Chroma Dense Vector Index]        [In-Process BM25 Index]         [parent_map.json]
(In-Process bge-large-en-v1.5)
       │                                 │
       └────────────────┬────────────────┘
                        ▼ (hybrid_retriever.py)
              [Hybrid Candidates (RRF)]
                        │
                        ▼ (reranker_client.py)
        [Cross-Encoder Rerank (bge-reranker-base)]
                        │
                        ▼ (Parent Swap)
          [Full Parent Chunk Contexts]
                        │
                        ▼ (prompt_builder.py + chat_llm.py)
          [Gemini 1.5 Flash Citation Generation]
                        │
                        ▼
          [Strict Citation [filename, p.X]]
```

---

## ⚡ Quick Start Workflow

### 1. Environment Setup

Copy `.env.example` to `.env` and add your free Google AI Studio API key:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 2. Start Dependencies in Docker (Chroma + Reranker)

```bash
docker compose up -d
```
* **Chroma DB:** `http://localhost:8002`
* **Reranker Microservice:** `http://localhost:8001`

### 3. Run the App Outside Docker (Local Python / Pixi)

```powershell
# 1. Run the offline ingestion pipeline on Docs/
pixi run ingest
# (or: python run_ingest.py)

# 2. Run the test suite
pixi run test
# (or: pytest tests/ -v)

# 3. Run automated Ragas evaluation (Faithfulness, Relevancy, Precision, Citations)
pixi run eval
# (or: python eval_ragas.py)

# 4. Launch the Streamlit Chat UI
pixi run ui
# (or: streamlit run streamlit_app.py)
```

---

## 📁 Repository Structure

```
Doc-Summarizer/
├── Docs/                     # User documents (PDF / DOCX)
├── data/                     # Ingestion artefacts (BM25 index, parent_map.json)
├── config.py                 # Single source of truth for configuration
├── ingest.py                 # pdfplumber + camelot text & table extraction
├── chunker.py                # Structure-aware parent/child split with static prefix
├── embeddings.py             # In-process sentence-transformers embedding generator
├── vector_store.py           # Chroma vector store wrapper
├── bm25_index.py             # BM25Okapi keyword index
├── parent_mapper.py          # Child-to-parent chunk lookup and persistence
├── hybrid_retriever.py       # Dense + BM25 Reciprocal Rank Fusion (RRF)
├── reranker/                 # Dockerized Cross-Encoder microservice (bge-reranker-base)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── service.py
├── reranker_client.py        # HTTP client for reranker service
├── intent_router.py          # Classifies Q&A vs. Summarization intent
├── prompt_builder.py         # Citation-enforced prompt assembler
├── chat_llm.py               # Google Gemini cloud LLM interface
├── summarizer.py             # Map-Reduce full document summarizer
├── session_memory.py         # Multi-turn conversation state manager
├── api.py                    # FastAPI server
├── streamlit_app.py          # Modern Streamlit UI with citation badges
├── pixi.toml                 # Pixi package and task management
├── docker-compose.yml        # Dependencies only (Chroma + Reranker)
└── tests/                    # TBV Test Suite
    ├── test_chunking.py
    ├── test_citations.py
    └── test_retrieval_eval.py
```
