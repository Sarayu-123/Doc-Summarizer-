"""
ingest.py — High-speed, table-aware text and table extraction.
Single Responsibility: Document extraction only.
Optimized with ThreadPoolExecutor for parallel multi-page parsing.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import os
import concurrent.futures
import pdfplumber

try:
    import docx

    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

# Number of worker processes for parallel PDF page extraction
_WORKERS = max(1, (os.cpu_count() or 4) - 1)


def _extract_page_worker(args) -> Dict[str, Any]:
    """
    Worker: extract text + tables from a single PDF page.
    Each thread opens its own pdfplumber handle to avoid shared-state issues.
    """
    pdf_path_str, page_idx, doc_name = args
    try:
        with pdfplumber.open(pdf_path_str) as pdf:
            page = pdf.pages[page_idx - 1]
            text = page.extract_text() or ""
            tables = _extract_tables(page)

        section_hint = "General"
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        for line in lines[:3]:
            if len(line) < 80 and (
                line.isupper()
                or line.istitle()
                or line.startswith("Chapter")
                or line.startswith("Section")
            ):
                section_hint = line
                break

        return {
            "source_doc": doc_name,
            "page_num": page_idx,
            "section_hint": section_hint,
            "raw_text": text,
            "tables": tables,
        }
    except Exception:
        return {
            "source_doc": doc_name,
            "page_num": page_idx,
            "section_hint": "General",
            "raw_text": "",
            "tables": [],
        }


def _extract_tables(page: Any) -> List[str]:
    """Extract tables from a pdfplumber page object and return markdown strings."""
    table_strings = []
    try:
        tables = page.extract_tables()
        for table in tables:
            if not table or len(table) < 2:
                continue
            headers = [
                str(cell).strip().replace("\n", " ") if cell is not None else ""
                for cell in table[0]
            ]
            if not any(headers):
                continue
            md_lines = ["| " + " | ".join(headers) + " |"]
            md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in table[1:]:
                row_cells = [
                    str(cell).strip().replace("\n", " ") if cell is not None else ""
                    for cell in row
                ]
                md_lines.append("| " + " | ".join(row_cells) + " |")
            table_strings.append("\n".join(md_lines))
    except Exception:
        pass
    return table_strings


def extract_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """
    Extract page-by-page text and tables from a PDF using parallel threads.
    Each thread opens its own pdfplumber handle — no GIL contention on I/O.
    Returns: List of {source_doc, page_num, section_hint, raw_text, tables}
    """
    doc_name = pdf_path.name
    pdf_path_str = str(pdf_path)

    with pdfplumber.open(pdf_path_str) as pdf:
        total_pages = len(pdf.pages)

    print(f"   Parsing {doc_name} ({total_pages} pages) with {_WORKERS} threads...")

    args_list = [(pdf_path_str, idx, doc_name) for idx in range(1, total_pages + 1)]

    results = [None] * total_pages
    completed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=_WORKERS) as executor:
        future_to_slot = {
            executor.submit(_extract_page_worker, args): args[1] - 1
            for args in args_list
        }
        for future in concurrent.futures.as_completed(future_to_slot):
            slot = future_to_slot[future]
            try:
                results[slot] = future.result()
            except Exception:
                results[slot] = {
                    "source_doc": doc_name,
                    "page_num": slot + 1,
                    "section_hint": "General",
                    "raw_text": "",
                    "tables": [],
                }
            completed += 1
            if completed % 50 == 0 or completed == total_pages:
                print(f"   -> Processed page {completed}/{total_pages}...")

    return [r for r in results if r is not None]


def extract_docx(docx_path: Path) -> List[Dict[str, Any]]:
    """
    Extract text and tables from a DOCX file (sequential — DOCX is already fast).
    Returns: List of {source_doc, page_num, section_hint, raw_text, tables}
    """
    if not DOCX_AVAILABLE:
        raise RuntimeError("python-docx is not installed.")

    doc = docx.Document(docx_path)
    doc_name = docx_path.name

    current_section = "General"
    accumulated_paras = []
    tables_found = []
    results = []
    page_approx = 1
    para_count = 0

    for element in doc.paragraphs:
        text = element.text.strip()
        if not text:
            continue

        if element.style.name.startswith("Heading") or element.style.name == "Title":
            if accumulated_paras:
                results.append(
                    {
                        "source_doc": doc_name,
                        "page_num": page_approx,
                        "section_hint": current_section,
                        "raw_text": "\n".join(accumulated_paras),
                        "tables": list(tables_found),
                    }
                )
                accumulated_paras = []
                tables_found = []
            current_section = text

        accumulated_paras.append(text)
        para_count += 1
        if para_count % 5 == 0:
            page_approx += 1

    for table in doc.tables:
        rows_data = []
        for row in table.rows:
            rows_data.append([cell.text.strip() for cell in row.cells])
        if rows_data and len(rows_data) > 1:
            headers = rows_data[0]
            md_lines = ["| " + " | ".join(headers) + " |"]
            md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
            for row in rows_data[1:]:
                md_lines.append("| " + " | ".join(row) + " |")
            tables_found.append("\n".join(md_lines))

    if accumulated_paras or tables_found:
        results.append(
            {
                "source_doc": doc_name,
                "page_num": page_approx,
                "section_hint": current_section,
                "raw_text": "\n".join(accumulated_paras),
                "tables": tables_found,
            }
        )

    return results


def load_documents(docs_dir: Path) -> List[Dict[str, Any]]:
    """Walk docs_dir and extract all supported documents (PDF, DOCX) in parallel."""
    all_pages = []
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        print(f"Docs directory '{docs_dir}' does not exist.")
        return []

    for file_path in sorted(docs_path.iterdir()):
        if file_path.name.startswith("~$") or file_path.name.startswith("."):
            continue
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            all_pages.extend(extract_pdf(file_path))
        elif ext in [".docx", ".doc"]:
            all_pages.extend(extract_docx(file_path))

    print(f"   Total extracted pages/sections: {len(all_pages)}")
    return all_pages
