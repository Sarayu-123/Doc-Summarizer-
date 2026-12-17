# 📑 Doc-Summarizer — Data Analysis Document Chatbot (RAG)

A citation-enforced RAG chatbot and document summarizer built for structured documents, reports, tables, and reference books.

Every Q&A response strictly cites `[filename, p.X]` and follows anti-hallucination contracts, with **Bring-Your-Own-Key (BYOK)** support for public deployments and full **Docker Compose** support for local self-hosting.

🔗 **Live Demo:** https://doc-summarizer-sarayu.vercel.app

---

## 🏛️ Architecture Overview

```
[Docs/ (PDF / DOCX)]
       │
       ▼ (ingest.py)
[pdfplumber Table & Text Extraction]
       │
       ▼ (chunker.py)
[Parent Chunks (~800 tok) -> Child Chunks (~175 tok) + Static Prefix]
       │
       ├──────────────────────────────────┬────────────────────────────────┐
       ▼ (embeddings.py + vector_store.py)▼ (bm25_index.py)                 ▼ (parent_mapper.py)
[Chroma Dense Vector Index]         [In-Process BM25 Index]          [parent_map.json]
(In-Process BAAI/bge-small-en-v1.5)
       │                                  │
       └────────────────┬─────────────────┘
                        ▼ (hybrid_retriever.py)
              [Hybrid Candidates (RRF)]
                        │
                        ▼ (reranker_client.py)
        [Cross-Encoder Rerank (BAAI/bge-reranker-base)]
                        │
                        ▼ (Parent Swap)
          [Full Parent Chunk Contexts]
                        │
                        ▼ (prompt_builder.py + chat_llm.py)
          [Google Gemini Citation Generation]
                        │
                        ▼
          [Strict Citation [filename, p.X]]
```

---

## 🔑 Gemini API Key (BYOK & Local `.env`)

- **Public / Hosted UI (BYOK):** Paste a free [Google AI Studio API key](https://aistudio.google.com/apikey) into the **🔑 Gemini API Key** field in the Streamlit sidebar. The key is stored only in your current browser session (`st.session_state`) and is never written to disk or shared with other users.
- **Local `.env` Fallback:** Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` for local Docker or Python runs:
  ```env
  GOOGLE_API_KEY=your_gemini_api_key_here
  ```
- **API Requests (`POST /chat`):** Optionally pass `"api_key"` in the JSON request body to override the server key per request.

---

## ⚡ Quick Start

### Option 1: Full Stack with Docker Compose (Recommended Local Setup)

Starts **Chroma (`1.5.9`)**, the **Cross-Encoder Reranker**, **FastAPI**, and the **Streamlit UI** together:

```powershell
docker compose up -d --build
```

- **Streamlit Chat UI:** http://localhost:8501
- **FastAPI Backend:** http://localhost:8000 (`/health`, `/docs_list`, `/chat`, `/ingest`)
- **Reranker Microservice:** http://localhost:8001 (`/health`, `/rerank`)
- **Chroma Vector DB:** http://localhost:8002

To re-run ingestion inside the running `app` container after adding files to `Docs/`:

```powershell
docker exec doc-summarizer-app python -u run_ingest.py
```

---

### Option 2: Run App Outside Docker (Local Python / Pixi)

Start only the supporting services (`chroma` + `reranker`) in Docker if desired:

```powershell
docker compose up -d chroma reranker
```

Then run ingestion, tests, evaluation, or the UI locally:

```powershell
# 1. Run the offline ingestion pipeline on Docs/
pixi run ingest
# (or: python run_ingest.py)

# 2. Run the unit & BYOK test suite
pixi run test
# (or: python -m pytest tests/ -v)

# 3. Run automated Ragas-style evaluation
pixi run eval
# (or: python eval_ragas.py)

# 4. Launch the Streamlit Chat UI (or `pixi run start` for API + UI)
pixi run ui
# (or: streamlit run streamlit_app.py)
```

---

### Option 3: Vercel Container Deployment

`Dockerfile.vercel` packages a single-container Streamlit deployment (pre-baking `BAAI/bge-small-en-v1.5` and the Chroma `PersistentClient` index under `data/chroma_db` at build time) for Vercel Container Functions. Visitors supply their own Gemini API key via the sidebar BYOK input.

---

## 📁 Repository Structure

```
Doc-Summarizer/
├── Docs/                     # Source documents (PDF / DOCX)
├── data/                     # Ingestion artefacts (bm25_index.pkl, parent_map.json, eval report)
├── config.py                 # Single source of truth for configuration
├── ingest.py                 # pdfplumber text & table extraction
├── chunker.py                # Structure-aware parent/child split with static prefix
├── embeddings.py             # In-process sentence-transformers embedding generator
├── vector_store.py           # Chroma HTTP / PersistentClient wrapper
├── bm25_index.py             # BM25Okapi keyword index
├── parent_mapper.py          # Child-to-parent chunk lookup and persistence
├── hybrid_retriever.py       # Dense + BM25 Reciprocal Rank Fusion (RRF)
├── reranker/                 # Dockerized Cross-Encoder microservice (bge-reranker-base)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── service.py
├── reranker_client.py        # HTTP client for reranker service (with graceful fallback)
├── intent_router.py          # Classifies Q&A vs. Summarization intent
├── prompt_builder.py         # Citation-enforced prompt assembler
├── chat_llm.py               # Google Gemini cloud LLM interface (BYOK + fallback)
├── summarizer.py             # Map-Reduce full document summarizer
├── session_memory.py         # Multi-turn conversation state manager
├── api.py                    # FastAPI server
├── streamlit_app.py          # Streamlit UI with BYOK sidebar and citation chips
├── run_ingest.py             # Offline ingestion pipeline CLI
├── eval_ragas.py             # Automated LLM-as-a-Judge RAG evaluation
├── Dockerfile                # Local app container (FastAPI + Streamlit)
├── Dockerfile.vercel         # Single-container deployment for Vercel
├── docker-compose.yml        # Full stack (chroma, reranker, app)
├── requirements.txt          # Python dependencies
├── pixi.toml                 # Pixi package and task management
└── tests/                    # Test Suite
    ├── test_chunking.py
    ├── test_citations.py
    └── test_retrieval_eval.py
```
