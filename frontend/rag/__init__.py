"""SENTINEL Person 4 Bilingual Hybrid RAG & Read-Only Local LLM Assistant package."""
from __future__ import annotations

from .chunking import (
    SOPChunk,
    detect_prompt_injection,
    load_approved_sop_chunks,
    sanitize_sop_text,
)
from .retrieval import (
    HybridSOPRetriever,
    detect_language,
    normalize_text,
    tokenize,
)
from .case_retrieval import (
    CaseContext,
    fetch_case_context,
    parse_query_intent,
)
from .assistant import (
    ASSISTANT_INDEX_VERSION,
    AssistantResponse,
    answer,
    generate_draft_timeline,
    local_llm,
    verify_citations_and_facts,
)

__all__ = [
    "ASSISTANT_INDEX_VERSION",
    "AssistantResponse",
    "CaseContext",
    "HybridSOPRetriever",
    "SOPChunk",
    "answer",
    "detect_language",
    "detect_prompt_injection",
    "fetch_case_context",
    "generate_draft_timeline",
    "load_approved_sop_chunks",
    "local_llm",
    "normalize_text",
    "parse_query_intent",
    "sanitize_sop_text",
    "tokenize",
    "verify_citations_and_facts",
]
