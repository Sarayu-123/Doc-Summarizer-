"""
intent_router.py — Heuristic intent classifier for routing user turns.
Single Responsibility: Determine whether query is a full-document summarization request or specific Q&A.
Must NOT contain: retrieval or LLM logic.
"""

from enum import Enum
import re


class Intent(str, Enum):
    SUMMARIZE = "summarize"
    QUESTION = "question"


SUMMARIZE_PATTERNS = [
    r"\bsummar(y|ize|ise|izing)\b",
    r"\boverview\b",
    r"\btldr\b",
    r"\btl;dr\b",
    r"\bwhat is this (doc|document|paper|book|report) about\b",
    r"\bgive me a summary\b",
    r"\bbrief overview\b",
    r"\bkey takeaways\b",
    r"\bmain points of\b",
]


def classify_intent(message: str) -> Intent:
    """
    Classify user message into Intent.SUMMARIZE or Intent.QUESTION.
    Uses regex heuristics — zero LLM overhead or latency.
    """
    cleaned = message.strip().lower()

    # Check for summarization keywords
    for pattern in SUMMARIZE_PATTERNS:
        if re.search(pattern, cleaned):
            return Intent.SUMMARIZE

    return Intent.QUESTION
