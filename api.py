"""
api.py — FastAPI HTTP interface wiring the RAG pipeline modules together.
Single Responsibility: HTTP routing, request validation, and pipeline orchestration.
Must NOT contain: internal embedding, vector search, reranking, or prompt logic.
"""

from typing import List, Dict, Any, Optional
import re
import uuid
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import config
from intent_router import classify_intent, Intent
from hybrid_retriever import hybrid_retrieve
from reranker_client import rerank_candidates
from parent_mapper import parent_mapper
from session_memory import session_memory
from prompt_builder import build_qa_prompt
from chat_llm import generate_chat_response
from summarizer import summarize_document
from run_ingest import run_pipeline

app = FastAPI(
    title="Doc-Summarizer RAG API",
    version="1.0.0",
    description="Data Analysis Document Chatbot with Citation Enforcement and Hybrid RAG",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., description="User query or summarization instruction")
    session_id: Optional[str] = Field(None, description="Conversation session ID")
    doc_filter: Optional[str] = Field(
        None, description="Filter search to specific source document name"
    )
    api_key: Optional[str] = Field(
        None, description="Optional user-provided Google Gemini API key"
    )


class CitationItem(BaseModel):
    source_doc: str
    page_str: str
    section: str


class ChatResponse(BaseModel):
    answer: str
    intent: str
    citations: List[CitationItem]
    session_id: str


def extract_citations_from_text(text: str) -> List[CitationItem]:
    """Parse out [filename, p.X] occurrences in the generated response."""
    citations = []
    # Match patterns like [Python-for-Data-Analysis.pdf, p.42] or [doc.pdf, p.10-12, Section]
    pattern = r"\[([^,\]]+),\s*(p\.[^,\]]+)(?:,\s*([^\]]+))?\]"
    matches = re.findall(pattern, text)
    seen = set()
    for doc, page, sec in matches:
        key = (doc.strip(), page.strip())
        if key not in seen:
            seen.add(key)
            citations.append(
                CitationItem(
                    source_doc=doc.strip(),
                    page_str=page.strip(),
                    section=sec.strip() if sec else "General",
                )
            )
    return citations


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "app": "doc-summarizer"}


@app.get("/docs_list")
def list_available_docs() -> Dict[str, List[str]]:
    docs = parent_mapper.get_all_documents()
    return {"documents": docs}


@app.post("/ingest")
def trigger_ingest(background_tasks: BackgroundTasks) -> Dict[str, str]:
    background_tasks.add_task(run_pipeline)
    return {"status": "Ingestion started in background"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    session_id = req.session_id or str(uuid.uuid4())
    user_message = req.message.strip()

    if not user_message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # 1. Intent Classification
    intent = classify_intent(user_message)

    # 2. Summarization Path
    if intent == Intent.SUMMARIZE:
        target_doc = req.doc_filter
        if not target_doc:
            docs = parent_mapper.get_all_documents()
            target_doc = docs[0] if docs else "document"

        answer = summarize_document(target_doc, api_key=req.api_key)
        citations = extract_citations_from_text(answer)
        session_memory.add_turn(session_id, "user", user_message)
        session_memory.add_turn(session_id, "assistant", answer)
        return ChatResponse(
            answer=answer,
            intent=intent.value,
            citations=citations,
            session_id=session_id,
        )

    # 3. Specific Q&A Path: Hybrid Retrieve -> Rerank -> Parent Swap -> Prompt -> LLM
    # A. Hybrid retrieval (dense + BM25)
    candidates = hybrid_retrieve(user_message, doc_filter=req.doc_filter)

    # B. Cross-encoder rerank
    reranked = rerank_candidates(user_message, candidates, top_k=config.RERANK_TOP_K)

    # C. Precision-to-search, Context-to-LLM: Swap child chunks for their PARENT chunks
    parent_chunks = []
    seen_parents = set()

    for cand in reranked:
        child_id = cand["child_id"]
        parent = parent_mapper.get_parent_by_child_id(child_id)
        if parent:
            pid = parent["parent_id"]
            if pid not in seen_parents:
                seen_parents.add(pid)
                parent_chunks.append(parent)

    # D. Fetch conversation history
    history = session_memory.get_history(session_id)

    # E. Build citation-forced prompt
    prompt = build_qa_prompt(user_message, parent_chunks, chat_history=history)

    # F. Cloud LLM generation
    answer = generate_chat_response(prompt, api_key=req.api_key)

    # G. Extract citations and update memory
    citations = extract_citations_from_text(answer)
    session_memory.add_turn(session_id, "user", user_message)
    session_memory.add_turn(session_id, "assistant", answer)

    return ChatResponse(
        answer=answer, intent=intent.value, citations=citations, session_id=session_id
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
