# Architecture — Data Analysis Document Chatbot (RAG)

## 1. Purpose

A chat interface over a fixed set of user-supplied data-analysis documents (reports, methodology docs, results with tables/stats). The user asks questions across one or more documents; every answer must cite `[filename, page]` and must not fabricate claims not present in the source material. A separate path handles whole-document summarization requests.

**Infra decision (final):** local embedding model, cloud LLM.
- **Embeddings**: local `bge-large-en-v1.5` (or similar) served by a local Ollama container inside Docker — no cloud dependency, no auth uncertainty, no per-call cost, and no data leaving the machine at ingestion time.
- **Chat LLM**: Ollama Cloud (single chat model — no separate contextualizer model needed, see below).
- **Reranker**: cannot run through Ollama at all (no rerank endpoint, local or cloud) — runs as its own small Dockerized Python service (`sentence-transformers` + `bge-reranker-base`).
- This removes the earlier "TBV fallback to local embeddings if cloud auth fails" contingency — local embeddings are now the primary design, not a fallback.
- **No LLM-based contextualization**: earlier drafts included an Anthropic-style Contextual Retrieval step (an LLM call per chunk to prepend a generated summary before embedding). Dropped for v1 — see section 8 for why.

## 2. Guiding principles (applied throughout)

- **SRP**: one module = one job (ingestion, chunking, embedding, retrieval, rerank, chat, citation formatting).
- **KISS**: no agentic routing, no multi-agent orchestration, no speculative abstraction layers.
- **DRY**: single config module, single prompt-template file, no duplicated chunk/parent logic across modules.
- **YAGNI**: no semantic (embedding-based) chunking, no vision-based figure parsing, no cross-document auto-comparison logic in v1 — structure-aware chunking already covers structured reports; add the rest only if real usage shows a gap.
- **TBV (Test Before Validate)**: every stage below ends in a concrete, inspectable check (chunk boundaries, retrieval hits, rerank order, citation correctness) before the next stage is allowed to build on top of it.

## 3. End-to-end data flow

**Ingestion (offline, run once per document set):**
```
Document (PDF/DOCX)
  → table-aware text + table extraction (pdfplumber / camelot)
  → structure-aware split into PARENT chunks (~700-1000 tokens, by heading/section)
  → split each parent into CHILD chunks (~150-200 tokens)
  → prepend a static metadata prefix to each child chunk: "[{source_doc}, {section}]"
       (no LLM call — section/doc name already known from structure-aware chunking)
  → embed child chunks with local embedding model (Ollama local container)
  → index child chunks: dense vector store (Chroma) + BM25 (in-process, e.g. rank_bm25)
  → persist parent_id → parent_chunk mapping (SQLite or a JSON store)
```

**Query time (per user turn):**
```
User message
  → intent check: "summarize whole document" vs. "specific question"
       — summarize → map-reduce / refine summarization path (bypasses retrieval)
       — question  → continue below
  → embed query (local embedding model)
  → hybrid retrieval: dense top-20-30 + BM25 top-20-30, merged/deduped on child chunks
  → cross-encoder rerank (Dockerized reranker service) → top-5
  → swap each surviving child chunk for its PARENT chunk (precision-to-search, context-to-LLM)
  → build citation-forced prompt (parent chunks + [filename, page] metadata + chat history)
  → Ollama Cloud chat LLM → answer with inline [filename, page] citations
  → if no supporting chunk found: LLM explicitly says the answer isn't in the documents
```

## 4. Module map (SRP boundaries — do not merge these)

| Module | Responsibility | Must NOT contain |
|---|---|---|
| `ingest.py` | Load PDFs/DOCX, extract text + tables | Chunking logic, embedding calls |
| `chunker.py` | Structure-aware parent split + child split + static metadata prefix (no LLM call) | Embedding, retrieval |
| `embeddings.py` | Wrap local Ollama embedding calls | Vector store logic, reranking |
| `vector_store.py` | Chroma add/query, metadata storage | Hybrid fusion logic, reranking, BM25 |
| `bm25_index.py` | In-process keyword index, build + query | Vector logic |
| `hybrid_retriever.py` | Merge dense + BM25 results, dedupe | Reranking, parent swap |
| `reranker_client.py` | Call the Dockerized cross-encoder service | Retrieval, chunking |
| `parent_mapper.py` | child_id → parent_chunk lookup | Retrieval scoring |
| `summarizer.py` | Map-reduce / refine full-document summarization | Q&A retrieval path |
| `prompt_builder.py` | Assemble the citation-forced prompt from chunks + history | LLM API calls themselves |
| `chat_llm.py` | Call Ollama Cloud chat model, parse response | Prompt construction, retrieval |
| `intent_router.py` | Classify "summarize" vs "question" | Anything downstream of routing |
| `session_memory.py` | Per-session chat history (in-memory dict, prototype) | Retrieval, LLM calls |
| `config.py` | All model names, chunk sizes, top-k values, endpoints — single source of truth | Any logic |
| `api.py` (FastAPI) | HTTP layer wiring the above together | Business logic itself |

**Drift point to watch for:** if hybrid-fusion or rerank logic gets written inside `vector_store.py`, that's a module-boundary violation — push it back into `hybrid_retriever.py` / `reranker_client.py`.

## 5. Tech stack (final)

| Component | Choice | Why |
|---|---|---|
| Table-aware extraction | `pdfplumber` (+ `camelot` if needed) | Data-analysis docs are table-heavy |
| Chunking | Structure-aware parent/child split + static metadata prefix, heading-based | Preserves statistical context; parent-child solves precision-vs-context tradeoff; metadata prefix gives chunks doc/section identity for free, no LLM call |
| Embeddings | Local `bge-large-en-v1.5` via local Ollama container (Docker) | No cloud auth dependency, no per-call cost, data stays local |
| Vector store | Chroma (Dockerized) | Simple, good metadata filtering for citations |
| Keyword index | BM25 (in-process library, e.g. `rank_bm25`) | Catches exact terms/stat names embeddings miss; no separate container needed (KISS) |
| Reranker | `bge-reranker-base` via `sentence-transformers`, own Docker service | Only way to get reranking — not available through Ollama at all |
| Chat LLM | Ollama Cloud (larger model) | Generation quality for citation-following |
| Backend | FastAPI | Thin HTTP layer over the pipeline |
| UI | Streamlit (prototype) | Fastest path to a working chat UI |
| Infra | Docker Compose | app container, Chroma container, reranker container, local-embedding Ollama container |

## 6. Docker Compose topology

```
services:
  app            # FastAPI + Streamlit, orchestrates the pipeline
  chroma         # vector store
  ollama-local   # local embedding model only (bge-large-en-v1.5)
  reranker       # sentence-transformers + bge-reranker-base
# Ollama Cloud is an external hosted API (OLLAMA_API_KEY env var) — not a container
```

## 7. Citation contract (non-negotiable prompt rule)

Every chunk passed to the chat LLM carries `source_doc`, `page`, and `section` metadata. The prompt instructs the model to cite every claim as `[filename, page]` and to explicitly say when information isn't present in the provided context — no exceptions, no paraphrased citations, no merged citations across sources.

## 8. Out of scope for v1 (YAGNI)

- **LLM-based contextualization (Anthropic-style Contextual Retrieval)** — dropped. Its cited ROI assumes prompt caching on Anthropic's API; on Ollama Cloud there's no caching discount, so it becomes a full uncached LLM call per child chunk at ingestion — real time and cost with every document set. It also mainly helps *retrieval-side* matching, and this pipeline already covers most of that gap for free: structure-aware chunking means each chunk's section/doc is already known metadata, and parent-child swap already fixes the *generation-side* context-loss problem. v1 uses a static `[{source_doc}, {section}]` prefix instead — zero LLM cost, same "chunk knows what it's from" benefit. Revisit only if the Stage 10 eval harness shows retrieval misses the static prefix doesn't fix.
- **DeepEval / RAGAS** — no eval framework dependency. The Stage 10 harness (`tests/test_retrieval_eval.py`) is a plain custom script: fixed Q&A pairs, check retrieval hit + citation correctness, print pass/fail. Pulling in a full eval framework adds a dependency and a learning curve for a fixed 10-15 pair set that a simple script covers just as well — revisit only if the eval set grows large enough that framework features (dashboards, standardized metrics, CI integration) start paying for themselves.
- Semantic (embedding-based) chunking — structure-aware chunking already covers headed/sectioned reports.
- Vision-based figure/chart description generation.
- Automatic cross-document comparison logic — handled by giving the LLM top-k-per-document chunks and letting it synthesize, not by a dedicated comparison module.
- Redis-backed session memory — in-memory dict is enough for a single-user prototype; revisit only if moving to multi-instance deployment.
- Query rewriting for vague follow-ups — add only if TBV testing shows multi-turn retrieval actually degrading.

## 9. File tree

```
project/
├── docker-compose.yml
├── config.py
├── ingest.py
├── chunker.py
├── embeddings.py
├── vector_store.py
├── bm25_index.py
├── hybrid_retriever.py
├── reranker/
│   ├── Dockerfile
│   └── service.py
├── parent_mapper.py
├── summarizer.py
├── prompt_builder.py
├── chat_llm.py
├── intent_router.py
├── session_memory.py
├── api.py
├── streamlit_app.py
└── tests/
    ├── test_chunking.py
    ├── test_retrieval_eval.py   # 10-15 Q&A pairs, TBV ground truth
    └── test_citations.py
```
