"""Backward-compatible facade for Person 4 Read-Only RAG Assistant (`frontend/rag/`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from .rag.assistant import (
    ASSISTANT_INDEX_VERSION,
    answer,
    generate_draft_timeline,
    local_llm,
    verify_citations_and_facts,
)
from .rag.case_retrieval import SAFE_EVENT_FIELDS as FIELDS, case_events_to_sources, fetch_case_context
from .rag.chunking import DEFAULT_SOP_DIR as SOP_DIR
from .rag.retrieval import HybridSOPRetriever, tokenize as words


def sop_sources(
    question: str,
    root: str | Path = SOP_DIR,
    *,
    mode: str = "hybrid",
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve approved SOP chunks using Lexical, Semantic, or Hybrid RAG."""
    retriever = HybridSOPRetriever(root=root)
    return [hit.to_source_dict() for hit in retriever.search(question, mode=mode, top_k=top_k)]


def case_sources(
    get: Callable[..., dict[str, Any]],
    case_id: str,
    *,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Fetch confirmed, allowlisted case event sources via read-only GET."""
    ctx = fetch_case_context(get, case_id, start_sec=start_sec, end_sec=end_sec)
    return case_events_to_sources(ctx)


__all__ = [
    "ASSISTANT_INDEX_VERSION",
    "FIELDS",
    "SOP_DIR",
    "answer",
    "case_sources",
    "generate_draft_timeline",
    "local_llm",
    "sop_sources",
    "verify_citations_and_facts",
    "words",
]
