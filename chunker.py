"""
chunker.py — Structure-aware parent/child chunking with static metadata prefixing.
Single Responsibility: Chunk creation and token-based boundaries.
Optimized with ThreadPoolExecutor for parallel child chunk generation.
Must NOT contain: embedding calls, retrieval.
"""

from typing import List, Dict, Any, Tuple
import uuid
import concurrent.futures
import os
import tiktoken
import config

try:
    tokenizer = tiktoken.get_encoding("cl100k_base")
except Exception:
    tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")

_CHUNK_WORKERS = max(1, (os.cpu_count() or 4))


def count_tokens(text: str) -> int:
    """Return token count using tiktoken."""
    return len(tokenizer.encode(text, disallowed_special=()))


def split_text_by_tokens(
    text: str, max_tokens: int, overlap_tokens: int = 0
) -> List[str]:
    """Split text into chunks of at most max_tokens with given token overlap."""
    tokens = tokenizer.encode(text, disallowed_special=())
    if not tokens:
        return []
    if len(tokens) <= max_tokens:
        return [text]

    chunks = []
    start = 0
    step = max(1, max_tokens - overlap_tokens)
    while start < len(tokens):
        chunk_tokens = tokens[start : start + max_tokens]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text.strip())
        if start + max_tokens >= len(tokens):
            break
        start += step
    return chunks


def build_parent_chunks(pages_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Group page extracts into structure-aware PARENT chunks (~800 tokens).
    Preserves document name, page range, section hints, and embedded tables.
    Sequential — ordering matters for page-range continuity.
    """
    parents = []
    current_parent_text = []
    current_tokens = 0
    current_source_doc = None
    current_section = "General"
    start_page = 1
    end_page = 1

    for page in pages_data:
        source_doc = page["source_doc"]
        page_num = page["page_num"]
        section = page.get("section_hint", "General")

        page_content = page["raw_text"]
        if page.get("tables"):
            tables_combined = "\n\n".join(page["tables"])
            page_content = f"{page_content}\n\n[Extracted Tables]:\n{tables_combined}"

        page_tokens = count_tokens(page_content)

        doc_changed = current_source_doc and source_doc != current_source_doc
        size_exceeded = (current_tokens + page_tokens) > config.PARENT_CHUNK_TOKENS

        if (doc_changed or size_exceeded) and current_parent_text:
            parent_id = str(uuid.uuid4())
            parent_full_text = "\n\n".join(current_parent_text)
            parents.append(
                {
                    "parent_id": parent_id,
                    "source_doc": current_source_doc,
                    "start_page": start_page,
                    "end_page": end_page,
                    "section": current_section,
                    "text": parent_full_text,
                    "token_count": count_tokens(parent_full_text),
                }
            )
            current_parent_text = []
            current_tokens = 0

        if not current_parent_text:
            current_source_doc = source_doc
            current_section = section
            start_page = page_num

        current_parent_text.append(page_content)
        current_tokens += page_tokens
        end_page = page_num

    if current_parent_text:
        parent_id = str(uuid.uuid4())
        parent_full_text = "\n\n".join(current_parent_text)
        parents.append(
            {
                "parent_id": parent_id,
                "source_doc": current_source_doc,
                "start_page": start_page,
                "end_page": end_page,
                "section": current_section,
                "text": parent_full_text,
                "token_count": count_tokens(parent_full_text),
            }
        )

    return parents


def _build_children_for_parent(parent: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    """
    Worker: generate all child chunks for a single parent chunk.
    Returns (child_list, parent_id, parent_data) so caller can build parent_map.
    """
    parent_id = parent["parent_id"]
    parent_text = parent["text"]
    source_doc = parent["source_doc"]
    start_page = parent["start_page"]
    end_page = parent["end_page"]
    section = parent["section"]
    page_str = (
        f"p.{start_page}"
        if start_page == end_page
        else f"p.{start_page}-{end_page}"
    )

    metadata_prefix = f"[{source_doc}, {page_str}, {section}]"

    raw_children = split_text_by_tokens(
        parent_text,
        max_tokens=config.CHILD_CHUNK_TOKENS,
        overlap_tokens=config.CHILD_OVERLAP_TOKENS,
    )

    child_chunks = []
    for idx, child_raw in enumerate(raw_children):
        child_id = f"{parent_id}_child_{idx}"
        full_child_text = f"{metadata_prefix}\n{child_raw}"
        child_chunks.append(
            {
                "child_id": child_id,
                "parent_id": parent_id,
                "text": full_child_text,
                "raw_child_text": child_raw,
                "source_doc": source_doc,
                "start_page": start_page,
                "end_page": end_page,
                "page_str": page_str,
                "section": section,
                "metadata_prefix": metadata_prefix,
                "token_count": count_tokens(full_child_text),
            }
        )

    return child_chunks, parent_id, parent


def build_child_chunks(
    parents: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Split parent chunks into CHILD chunks (~175 tokens) using parallel threads.
    Prepends static metadata prefix: "[{source_doc}, p.X-Y, {section}]".
    Returns:
      - child_chunks: list of dicts for vector index & BM25
      - parent_map: dict of parent_id -> parent_data
    """
    all_child_chunks = []
    parent_map = {}

    print(f"   Splitting {len(parents)} parent chunks into children using {_CHUNK_WORKERS} threads...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=_CHUNK_WORKERS) as executor:
        futures = [executor.submit(_build_children_for_parent, p) for p in parents]
        for future in concurrent.futures.as_completed(futures):
            child_list, parent_id, parent_data = future.result()
            parent_map[parent_id] = parent_data
            all_child_chunks.extend(child_list)

    # Re-sort children by (source_doc, start_page, child_id) for deterministic output
    all_child_chunks.sort(key=lambda c: (c["source_doc"], c["start_page"], c["child_id"]))

    return all_child_chunks, parent_map
