"""Permission-Scoped Case Retrieval with Time-Range Filtering and NL Query Intent Parsing.

Security invariants (Technical Plan pp. 9-11):
- Receives ONLY a read-only `get(path, **params)` callable bound to the authenticated user's
  Bearer token so RBAC and `allowed_sites` are enforced server-side on every call.
- Never reads or returns `appearance_feature`, raw video paths, or credentials.
- Separates confirmed reviewed events from unreviewed/pending items (surfaced as unresolved questions).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
from typing import Any, Callable, Optional

from ..api import seg
from .retrieval import detect_language, normalize_text


SAFE_EVENT_FIELDS: tuple[str, ...] = (
    "event_id",
    "event_type",
    "rule_id",
    "rule_version",
    "site_id",
    "camera_id",
    "zone_id",
    "segment_id",
    "observed_interval",
    "duration_sec",
    "review_state",
    "quality_state",
    "coverage_gaps",
    "clock_uncertainty_ms",
    "identity_verified",
    "description",
    "created_at",
)

_TIME_RANGE_RE = re.compile(
    r"(?:from|between|من|بين)\s+(\d+(?:\.\d+)?)\s*(?:s|sec|seconds|ث|ثانية|ثوان)?\s*(?:to|and|-|إلى|الى|و)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_CAMERA_ID_RE = re.compile(r"\b(CAM_[A-Za-z0-9_-]+|HallWide|HallSeg|Showroom|PC|PF)\b", re.IGNORECASE)


@dataclass
class QueryIntent:
    language: str
    intent: str  # "draft_timeline" | "case_events" | "sop_procedure" | "hybrid_case_sop"
    camera_filter: Optional[str] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None


@dataclass
class CaseContext:
    case_id: str
    site_id: str
    title: str
    status: str
    confirmed_events: list[dict[str, Any]] = field(default_factory=list)
    unreviewed_events: list[dict[str, Any]] = field(default_factory=list)
    rejected_events: list[dict[str, Any]] = field(default_factory=list)
    coverage_gaps_present: bool = False
    unverified_clock_present: bool = False


def parse_query_intent(question: str) -> QueryIntent:
    """Extract language, high-level intent, optional camera ID, and numeric time range from NL query."""
    lang = detect_language(question)
    norm = normalize_text(question)

    cam_m = _CAMERA_ID_RE.search(question or "")
    camera_filter = cam_m.group(1) if cam_m else None

    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    tm = _TIME_RANGE_RE.search(question or "")
    if tm:
        a, b = float(tm.group(1)), float(tm.group(2))
        start_sec, end_sec = (min(a, b), max(a, b))

    timeline_markers = ("timeline", "summary", "summarize", "chronological", "draft", "ملخص", "الجدول الزمني", "لخص", "تسلسل")
    sop_markers = ("sop", "procedure", "policy", "checklist", "rule", "how should", "اجراء", "إجراء", "سياسه", "سياسة", "قائمه تحقق", "قائمة تحقق", "ماذا افعل")
    case_markers = ("case", "event", "happened", "confirmed", "camera", "zone", "dwell", "occupancy", "حاله", "حالة", "حدث", "احداث", "أحداث", "كاميرا", "ماذا حدث")

    has_timeline = any(m in norm for m in timeline_markers)
    has_sop = any(m in norm for m in sop_markers)
    has_case = any(m in norm for m in case_markers) or camera_filter is not None or start_sec is not None

    if has_timeline:
        intent = "draft_timeline"
    elif has_sop and has_case:
        intent = "hybrid_case_sop"
    elif has_sop:
        intent = "sop_procedure"
    else:
        intent = "case_events"

    return QueryIntent(
        language=lang,
        intent=intent,
        camera_filter=camera_filter,
        start_sec=start_sec,
        end_sec=end_sec,
    )


def _event_overlaps_range(
    event: dict[str, Any],
    *,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    created_after: Optional[datetime] = None,
    created_before: Optional[datetime] = None,
) -> bool:
    interval = event.get("observed_interval") or {}
    ev_start = interval.get("start_sec")
    ev_end = interval.get("end_sec", ev_start)
    if start_sec is not None and ev_end is not None and float(ev_end) < float(start_sec):
        return False
    if end_sec is not None and ev_start is not None and float(ev_start) > float(end_sec):
        return False

    if created_after is not None or created_before is not None:
        raw_created = event.get("created_at")
        if raw_created:
            try:
                dt = datetime.fromisoformat(str(raw_created).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if created_after is not None and dt < created_after:
                    return False
                if created_before is not None and dt > created_before:
                    return False
            except ValueError:
                pass
    return True


def _sanitize_event_payload(event: dict[str, Any]) -> dict[str, Any]:
    return {k: event.get(k) for k in SAFE_EVENT_FIELDS}


def fetch_case_context(
    get: Callable[..., dict[str, Any]],
    case_id: str,
    *,
    start_sec: Optional[float] = None,
    end_sec: Optional[float] = None,
    camera_id: Optional[str] = None,
    created_after: Optional[datetime] = None,
    created_before: Optional[datetime] = None,
    max_events: int = 100,
) -> CaseContext:
    """Fetch case-scoped events via the authenticated user's read-only GET function.

    Raises whatever authorization/API error `get` raises (e.g., 403 site_access_denied)
    so unauthorized cases can NEVER leak.
    """
    case_data = get(f"/cases/{seg(case_id)}")
    ctx = CaseContext(
        case_id=str(case_data.get("case_id") or case_id),
        site_id=str(case_data.get("site_id") or "default"),
        title=str(case_data.get("title") or ""),
        status=str(case_data.get("status") or "open"),
    )

    event_ids = list(case_data.get("event_ids") or [])[:max_events]
    for eid in event_ids:
        raw_ev = get(f"/events/{seg(eid)}")
        if camera_id and str(raw_ev.get("camera_id") or "").lower() != camera_id.lower():
            continue
        if not _event_overlaps_range(
            raw_ev,
            start_sec=start_sec,
            end_sec=end_sec,
            created_after=created_after,
            created_before=created_before,
        ):
            continue

        safe_ev = _sanitize_event_payload(raw_ev)
        if safe_ev.get("coverage_gaps"):
            ctx.coverage_gaps_present = True
        if safe_ev.get("clock_uncertainty_ms") is None:
            ctx.unverified_clock_present = True

        state = str(safe_ev.get("review_state") or "pending").lower()
        if state == "confirmed":
            ctx.confirmed_events.append(safe_ev)
        elif state == "rejected":
            ctx.rejected_events.append(safe_ev)
        else:
            ctx.unreviewed_events.append(safe_ev)

    # Sort chronologically by observed_interval.start_sec
    def _sort_key(e: dict[str, Any]) -> tuple[float, str]:
        iv = e.get("observed_interval") or {}
        return (float(iv.get("start_sec") or 0.0), str(e.get("event_id") or ""))

    ctx.confirmed_events.sort(key=_sort_key)
    ctx.unreviewed_events.sort(key=_sort_key)
    ctx.rejected_events.sort(key=_sort_key)
    return ctx


def case_events_to_sources(ctx: CaseContext) -> list[dict[str, Any]]:
    """Convert confirmed reviewed events in a CaseContext into allowlisted RAG sources."""
    sources: list[dict[str, Any]] = []
    for ev in ctx.confirmed_events:
        sources.append(
            {
                "id": str(ev["event_id"]),
                "source_type": "reviewed_observation",
                "camera_id": ev.get("camera_id"),
                "zone_id": ev.get("zone_id"),
                "event_type": ev.get("event_type"),
                "observed_interval": ev.get("observed_interval"),
                "review_state": ev.get("review_state"),
                "text": json.dumps(ev, ensure_ascii=False),
                "structured": ev,
            }
        )
    return sources
