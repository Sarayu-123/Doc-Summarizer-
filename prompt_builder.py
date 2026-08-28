"""
prompt_builder.py — Citation-enforced prompt assembly.
Single Responsibility: Assemble system prompt, contextual chunks, history, and query into final prompt.
Must NOT contain: LLM API calls, retrieval logic, parent lookups.
"""

from typing import List, Dict, Any

SYSTEM_PROMPT = """You are an accurate, strict, and helpful data analysis document assistant.
Your answers MUST adhere strictly to the following rules:

1. SOURCE CITATION CONTRACT (STRICT):
   - You must answer ONLY using the information provided in the Context below.
   - For EVERY substantive claim, fact, data point, or statement in your response, cite the source using the exact format: [filename, p.X] (or [filename, p.X-Y] for page ranges).
   - Never fabricate, assume, or extrapolate facts beyond what is explicitly written in the provided context.

2. ABSENCE OF INFORMATION:
   - If the provided Context does not contain the answer to the user's question, you MUST explicitly state: "The provided documents do not contain information to answer this question." Do NOT attempt to guess or answer from external knowledge.

3. STRUCTURE AND TABLES:
   - When citing numbers or table data from the context, present them clearly (using bullet points or markdown tables where helpful) with their source citation attached.
"""


def build_qa_prompt(
    query: str,
    parent_chunks: List[Dict[str, Any]],
    chat_history: List[Dict[str, str]] = None,
) -> str:
    """
    Assemble the complete prompt for specific document Q&A.
    Formats parent context with clear headers and source metadata.
    """
    # Format context blocks
    context_blocks = []
    for idx, p in enumerate(parent_chunks, start=1):
        doc = p.get("source_doc", "Document")
        page_str = p.get("page_str", f"p.{p.get('start_page', 1)}")
        section = p.get("section", "General")
        text = p.get("text", "")

        block = f"--- Context Block {idx} [{doc}, {page_str}, {section}] ---\n{text}\n"
        context_blocks.append(block)

    formatted_context = (
        "\n".join(context_blocks) if context_blocks else "NO MATCHING CONTEXT FOUND."
    )

    # Format history
    history_lines = []
    if chat_history:
        for turn in chat_history:
            role_label = "User" if turn["role"] == "user" else "Assistant"
            history_lines.append(f"{role_label}: {turn['content']}")
    formatted_history = (
        "\n".join(history_lines) if history_lines else "No previous conversation."
    )

    prompt = f"""{SYSTEM_PROMPT}

==============================
CONTEXT FROM DOCUMENTS:
==============================
{formatted_context}

==============================
CONVERSATION HISTORY:
==============================
{formatted_history}

==============================
USER QUESTION:
==============================
{query}

Assistant Response (remember to cite every claim as [filename, p.X]):"""

    return prompt


def build_summarize_batch_prompt(source_doc: str, text_batch: str) -> str:
    """Prompt for summarizing a batch of parent chunks during map phase."""
    return f"""You are a document analysis assistant.
Summarize the following excerpt from the document '{source_doc}'.
Preserve key themes, major statistical findings, methodologies, and important table points.
Include citations formatted as [{source_doc}, p.X] based on page indicators in the text.

Excerpt:
{text_batch}

Summary:"""


def build_summarize_reduce_prompt(source_doc: str, batch_summaries: List[str]) -> str:
    """Prompt for combining batch summaries into a coherent comprehensive document summary."""
    joined_summaries = "\n\n---\n\n".join(batch_summaries)
    return f"""You are a document analysis assistant.
Synthesize the following section summaries of '{source_doc}' into a structured, comprehensive executive summary.

Include:
1. Executive Overview
2. Key Topics & Methodologies Covered
3. Important Findings & Data Structures
4. Summary of Major Tables / Datasets

Ensure source citations [{source_doc}, p.X] are retained where applicable.

Section Summaries:
{joined_summaries}

Comprehensive Document Summary:"""
