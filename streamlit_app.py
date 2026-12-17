"""
streamlit_app.py — Modern, polished interactive UI for Doc-Summarizer RAG Chatbot.
Features:
- Sleek dark-mode aesthetic with custom badge rendering
- Interactive citation chips
- Document selector & ingestion runner
- Session management & intent inspection
"""

import os
import streamlit as st
import uuid
import re
import requests
import config
from intent_router import classify_intent, Intent
from parent_mapper import parent_mapper

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Doc-Summarizer RAG",
    page_icon="📑",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for Modern UI ───────────────────────────────────────────────────
st.markdown(
    """
<style>
    /* Main container styling */
    .stApp {
        background-color: #0e1117;
        color: #e0e6ed;
    }
    
    /* Header styling */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #38ef7d 0%, #11998e 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #8b9bb4;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    /* Citation badge */
    .citation-chip {
        display: inline-block;
        background-color: #1e293b;
        color: #38bdf8;
        border: 1px solid #334155;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 2px 4px 2px 0;
    }

    /* Intent Badge */
    .intent-badge {
        display: inline-block;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .intent-qa {
        background-color: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
    }
    .intent-summary {
        background-color: rgba(168, 85, 247, 0.15);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.3);
    }

    /* Message card styling */
    .chat-bubble {
        padding: 16px 20px;
        border-radius: 12px;
        margin-bottom: 12px;
        line-height: 1.6;
    }
    .user-bubble {
        background-color: #1e293b;
        border: 1px solid #334155;
        color: #f1f5f9;
    }
    .bot-bubble {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        color: #e2e8f0;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ── Session State Initialization ───────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "selected_doc" not in st.session_state:
    st.session_state.selected_doc = "All Documents"
if "user_api_key" not in st.session_state:
    st.session_state.user_api_key = ""

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔑 Gemini API Key")
    user_key_input = st.text_input(
        "Google Gemini API Key:",
        value=st.session_state.user_api_key,
        type="password",
        placeholder="AIza...",
        help="Kept only in your current browser session. Get a free key at https://aistudio.google.com/apikey",
    )
    st.session_state.user_api_key = user_key_input.strip()
    has_server_key = bool(config.GOOGLE_API_KEY or os.getenv("GOOGLE_API_KEY"))

    if st.session_state.user_api_key:
        st.success("Using your session API key")
    elif has_server_key:
        st.info("Using server-configured API key (or enter your own above)")
    else:
        st.warning(
            "Enter a free [Google AI Studio API key](https://aistudio.google.com/apikey) above to chat."
        )

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base")

    # Reload documents
    available_docs = parent_mapper.get_all_documents()

    if available_docs:
        st.success(f"**{len(available_docs)} document(s) indexed**")
        for doc in available_docs:
            st.markdown(f"- 📄 `{doc}`")
    else:
        st.warning("No documents indexed yet. Run ingestion below.")

    st.markdown("---")
    st.markdown("### ⚙️ Search Scope")
    doc_options = ["All Documents"] + available_docs
    st.session_state.selected_doc = st.selectbox(
        "Filter by Document:", options=doc_options, index=0
    )

    st.markdown("---")
    st.markdown("### 🛠️ Actions")
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    st.markdown("---")
    st.markdown("### 🏷️ System Architecture")
    st.caption("• **Embeddings:** In-Process Local (`BAAI/bge-large-en-v1.5`)")
    st.caption("• **Reranker:** Cross-Encoder (`bge-reranker-base`)")
    st.caption("• **LLM:** Google Gemini (`gemini-1.5-flash`)")
    st.caption("• **Retrieval:** Hybrid Dense + BM25 with Parent-Swap")


# ── Main Chat Area ─────────────────────────────────────────────────────────────
st.markdown(
    '<div class="main-header">📑 Data Analysis Document Assistant</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-header">Accurate, citation-enforced answers across your reports, tables, and methodology documents.</div>',
    unsafe_allow_html=True,
)

# Suggested queries if chat is empty
if not st.session_state.messages:
    st.markdown("#### 💡 Quick Prompts:")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📊 Summarize the document", use_container_width=True):
            st.session_state.pending_prompt = (
                "Summarize the key contents and chapters of this document."
            )
            st.rerun()
    with col2:
        if st.button("🐼 What is a DataFrame in Pandas?", use_container_width=True):
            st.session_state.pending_prompt = (
                "What is a DataFrame in Pandas and how is it structured?"
            )
            st.rerun()
    with col3:
        if st.button("🔍 Explain GroupBy operations", use_container_width=True):
            st.session_state.pending_prompt = (
                "Explain GroupBy mechanics and aggregation operations."
            )
            st.rerun()

# Render Message History
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            # Display Intent Badge
            intent_cls = (
                "intent-summary" if msg.get("intent") == "summarize" else "intent-qa"
            )
            intent_text = (
                "📋 Full Document Summary"
                if msg.get("intent") == "summarize"
                else "🔍 Precision Q&A"
            )
            st.markdown(
                f'<span class="intent-badge {intent_cls}">{intent_text}</span>',
                unsafe_allow_html=True,
            )

            st.markdown(msg["content"])

            # Display Citations as formatted chips
            if msg.get("citations"):
                st.markdown("**Sources & Citations:**")
                chip_html = ""
                for cite in msg["citations"]:
                    doc_name = cite.get("source_doc", "Doc")
                    p_str = cite.get("page_str", "")
                    sec = cite.get("section", "")
                    chip_html += (
                        f'<span class="citation-chip">📍 {doc_name} ({p_str})</span>'
                    )
                st.markdown(chip_html, unsafe_allow_html=True)
        else:
            st.markdown(msg["content"])

# Check for pending prompt from buttons
prompt_input = st.chat_input("Ask a question about your documents, stats, or tables...")
if hasattr(st.session_state, "pending_prompt") and st.session_state.pending_prompt:
    prompt_input = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

# ── Handle New Query ───────────────────────────────────────────────────────────
if prompt_input:
    effective_api_key = (
        st.session_state.user_api_key
        or config.GOOGLE_API_KEY
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()

    if not effective_api_key:
        st.warning(
            "Please enter your Google Gemini API Key in the sidebar first "
            "(get a free key at https://aistudio.google.com/apikey)."
        )
    else:
        # 1. Display User Message
        st.session_state.messages.append({"role": "user", "content": prompt_input})
        with st.chat_message("user"):
            st.markdown(prompt_input)

        # 2. Query API / Local Pipeline
        with st.chat_message("assistant"):
            with st.spinner(
                "Searching document indices & generating citation-backed response..."
            ):
                doc_filter = (
                    None
                    if st.session_state.selected_doc == "All Documents"
                    else st.session_state.selected_doc
                )

                # Direct pipeline execution through in-process modules
                from api import chat_endpoint, ChatRequest

                req = ChatRequest(
                    message=prompt_input,
                    session_id=st.session_state.session_id,
                    doc_filter=doc_filter,
                    api_key=st.session_state.user_api_key or None,
                )
                res_obj = chat_endpoint(req)
                answer = res_obj.answer
                intent = res_obj.intent
                citations = [c.model_dump() for c in res_obj.citations]

                # Render response
                intent_cls = "intent-summary" if intent == "summarize" else "intent-qa"
                intent_text = (
                    "📋 Full Document Summary"
                    if intent == "summarize"
                    else "🔍 Precision Q&A"
                )
                st.markdown(
                    f'<span class="intent-badge {intent_cls}">{intent_text}</span>',
                    unsafe_allow_html=True,
                )

                st.markdown(answer)

                if citations:
                    st.markdown("**Sources & Citations:**")
                    chip_html = ""
                    for cite in citations:
                        doc_name = cite.get("source_doc", "Doc")
                        p_str = cite.get("page_str", "")
                        chip_html += (
                            f'<span class="citation-chip">📍 {doc_name} ({p_str})</span>'
                        )
                    st.markdown(chip_html, unsafe_allow_html=True)

                # Store in session state
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "intent": intent,
                        "citations": citations,
                    }
                )
