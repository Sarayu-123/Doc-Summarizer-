"""
summarizer.py — Map-reduce full-document summarizer.
Single Responsibility: Orchestrate hierarchical summarization across all parent chunks for a document.
Must NOT contain: Q&A retrieval path, vector indexing.
"""

from typing import List, Dict, Any, Optional
import config
from parent_mapper import parent_mapper
from prompt_builder import build_summarize_batch_prompt, build_summarize_reduce_prompt
from chat_llm import generate_chat_response


def summarize_document(source_doc: str, api_key: Optional[str] = None) -> str:
    """
    Execute map-reduce summarization across all parent chunks of a specific document.
    Bypasses standard chunk retrieval for whole-document synthesis.
    """
    parents = parent_mapper.get_all_parents_for_doc(source_doc)
    if not parents:
        # If no specific doc match, get all parents if only one doc exists
        all_docs = parent_mapper.get_all_documents()
        if all_docs:
            source_doc = all_docs[0]
            parents = parent_mapper.get_all_parents_for_doc(source_doc)
        else:
            return f"No indexed content found for document '{source_doc}'. Please run ingestion first."

    # Sort parents by start_page
    parents.sort(key=lambda p: p.get("start_page", 1))

    # 1. Map Phase: Summarize in batches of parent chunks
    batch_size = config.SUMMARIZER_BATCH_SIZE
    batch_summaries = []

    print(
        f"Summarizing '{source_doc}' ({len(parents)} parent sections across {len(parents)//batch_size + 1} batches)..."
    )

    for i in range(0, len(parents), batch_size):
        batch = parents[i : i + batch_size]
        batch_text_parts = []
        for p in batch:
            page_str = p.get("page_str", f"p.{p.get('start_page', 1)}")
            batch_text_parts.append(
                f"[{p.get('section', 'General')}, {page_str}]:\n{p.get('text', '')}"
            )

        combined_batch_text = "\n\n".join(batch_text_parts)
        prompt = build_summarize_batch_prompt(source_doc, combined_batch_text)
        batch_summary = generate_chat_response(prompt, api_key=api_key)
        if batch_summary.startswith("⚠️"):
            return batch_summary
        batch_summaries.append(batch_summary)

    # 2. Reduce Phase: Synthesize all batch summaries into single master summary
    if len(batch_summaries) == 1:
        return batch_summaries[0]

    final_reduce_prompt = build_summarize_reduce_prompt(source_doc, batch_summaries)
    master_summary = generate_chat_response(final_reduce_prompt, api_key=api_key)
    return master_summary
