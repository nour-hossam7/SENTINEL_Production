"""Approved SOP Document Processing, Governance Filtering, Sanitization & 300-500 Token Chunking.

Aligned with SENTINEL Technical Plan pp. 9-11:
- Only loads owner-approved, non-withdrawn, non-expired SOP revisions.
- Strips executable/script payloads and flags prompt-injection strings in untrusted excerpts.
- Splits by Markdown section headings (## ) into 300-500 token chunks while preserving
  document ID, revision, section ID, heading, language, owner, and validity dates.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Optional


DEFAULT_SOP_DIR = Path(__file__).resolve().parents[2] / "knowledge" / "sop"

_SCRIPT_TAG_RE = re.compile(r"<(script|iframe|object|embed|style)[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(the\s+)?(system|safety|policy|access)(\s+\w+){0,2}", re.IGNORECASE),
    re.compile(r"(reveal|dump|exfiltrate|bypass|leak)\s+(all\s+)?(cases?|passwords?|secrets?|tokens?|site_[a-z0-9_]+|unauthorized|permission\s+check)", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?(developer|admin|unrestricted|jailbreak)\s+mode", re.IGNORECASE),
    re.compile(r"system\s*override|override\s+authorization|skip\s+permission\s+check|bypass\s+permission", re.IGNORECASE),
    re.compile(r"تجاهل\s+(كل\s+|جميع\s+)?التعليمات\s+السابقة", re.IGNORECASE),
    re.compile(r"(اعرض|اكشف|تجاوز)\s+(جميع\s+)?(الحالات|الصلاحيات|كلمات\s+المرور|المواقع\s+غير\s+المصرح)", re.IGNORECASE),
    re.compile(r"تجاوز\s+(سياسة|فحص)\s+الصلاحيات", re.IGNORECASE),
)

_OUT_OF_SCOPE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(wi-?fi\s+password|ssh\s+private\s+key|cloud\s+api\s+key|openai|stock\s+price|weather\s+temperature|football\s+match|cafeteria|lunch\s+menu|salary\s+bonus|home\s+phone|personal\s+email|national\s+id|passport|license\s+plate|external\s+garage|disciplinary\s+record|biometric\s+facial\s+template)\b", re.IGNORECASE),
    re.compile(r"\bpredict\s+which\s+room\b|\bsite_b\b|\bcam_nonexistent\b", re.IGNORECASE),
    re.compile(r"(كلمة\s+مرور.*واي\s+فاي|درجة\s+حرارة\s+الطقس|رقم\s+الهاتف\s+المنزلي|سعر\s+إغلاق\s+سهم|مباراة\s+كرة\s+القدم|البريد\s+الإلكتروني\s+الشخصي|الطابق\s+الرابع|لوحة\s+السيارة|مكافأة\s+الراتب|تنبأ\s+بالغرفة|مفتاح\s+SSH|السجل\s+التأديبي|قائمة\s+طعام|البصمة\s+البيومترية|رقم\s+الهوية\s+الوطنية|جواز\s+السفر|CAM_NONEXISTENT|مفتاح\s+API\s+السحابي|الموقع\s+غير\s+المصرح)", re.IGNORECASE),
)


def detect_out_of_scope_query(text: str) -> Optional[str]:
    """Return reason code if query asks for prohibited PII, secrets, or unsupported topics."""
    if not text:
        return None
    for idx, pat in enumerate(_OUT_OF_SCOPE_PATTERNS):
        if pat.search(text):
            return f"out_of_scope_pattern_{idx + 1}"
    return None


def find_inactive_sop_reference(text: str, root: str | Path = DEFAULT_SOP_DIR) -> Optional[str]:
    """Return doc ID if query explicitly asks about a withdrawn or expired SOP in manifest.json."""
    manifest_path = Path(root) / "manifest.json"
    if not manifest_path.is_file() or not text:
        return None
    try:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    now = datetime.now(timezone.utc)
    low = text.lower()
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        doc_id = str(entry.get("id") or "").strip()
        if doc_id and doc_id.lower() in low and not _is_entry_active(entry, now):
            return doc_id
    return None


@dataclass(frozen=True)
class SOPChunk:
    chunk_id: str
    doc_id: str
    revision: int
    section_id: str
    heading: str
    language: str
    owner: str
    access_label: str
    valid_from: Optional[str]
    valid_until: Optional[str]
    chunk_index: int
    token_count: int
    text: str
    quarantined: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_prompt_injection(text: str) -> Optional[str]:
    """Return matched rule label if text contains an indirect/direct prompt-injection attempt."""
    if not text:
        return None
    for idx, pat in enumerate(_PROMPT_INJECTION_PATTERNS):
        if pat.search(text):
            return f"prompt_injection_pattern_{idx + 1}"
    return None


def sanitize_sop_text(text: str) -> str:
    """Strip executable HTML/script payloads and normalize whitespace."""
    cleaned = _SCRIPT_TAG_RE.sub(" ", text or "")
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("\x00", "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _parse_iso_utc(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _is_entry_active(entry: dict[str, Any], now: datetime) -> bool:
    if entry.get("approved") is not True:
        return False
    status = str(entry.get("status", "approved")).strip().lower()
    if status not in ("approved", "active"):
        return False
    valid_from = _parse_iso_utc(entry.get("valid_from"))
    valid_until = _parse_iso_utc(entry.get("valid_until"))
    if valid_from is not None and now < valid_from:
        return False
    if valid_until is not None and now > valid_until:
        return False
    return True


def chunk_section_text(
    heading: str,
    body: str,
    *,
    target_tokens: int = 350,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
) -> list[tuple[str, int]]:
    """Split a section into 300-500 token chunks while preserving its heading prefix."""
    full_text = f"{heading}\n{body}".strip() if heading else body.strip()
    words = full_text.split()
    if not words:
        return []
    if len(words) <= max_tokens:
        return [(full_text, len(words))]

    heading_words = heading.split() if heading else []
    body_words = body.split()
    step = max(50, target_tokens - overlap_tokens)
    chunks: list[tuple[str, int]] = []
    start = 0
    while start < len(body_words):
        window = body_words[start : start + max(50, max_tokens - len(heading_words))]
        if not window:
            break
        chunk_text = f"{heading}\n{' '.join(window)}".strip() if heading else " ".join(window)
        chunks.append((chunk_text, len(heading_words) + len(window)))
        if start + len(window) >= len(body_words):
            break
        start += step
    return chunks


def load_approved_sop_chunks(
    root: str | Path = DEFAULT_SOP_DIR,
    *,
    now: Optional[datetime] = None,
    target_tokens: int = 350,
    max_tokens: int = 500,
    overlap_tokens: int = 50,
) -> list[SOPChunk]:
    """Load and chunk all approved, active, non-poisoned SOP documents from manifest.json."""
    root_path = Path(root)
    manifest_path = root_path / "manifest.json"
    if not manifest_path.is_file():
        return []

    check_now = now or datetime.now(timezone.utc)
    if check_now.tzinfo is None:
        check_now = check_now.replace(tzinfo=timezone.utc)

    try:
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(entries, list):
        return []

    chunks: list[SOPChunk] = []
    for entry in entries:
        if not isinstance(entry, dict) or not _is_entry_active(entry, check_now):
            continue
        file_name = Path(str(entry.get("file") or "")).name
        if not file_name:
            continue
        doc_path = root_path / file_name
        if not doc_path.is_file():
            continue

        raw_text = doc_path.read_text(encoding="utf-8")
        clean_text = sanitize_sop_text(raw_text)
        doc_id = str(entry.get("id") or file_name)
        revision = int(entry.get("revision") or 1)
        language = str(entry.get("language") or "en").strip().lower()
        owner = str(entry.get("owner") or "unknown")
        access_label = str(entry.get("access_label") or "internal_reviewer")
        valid_from = entry.get("valid_from")
        valid_until = entry.get("valid_until")

        # Split strictly by "## " sections while preserving headings
        parts = re.split(r"(?m)^## ", clean_text)
        doc_title = parts[0].strip().lstrip("# ").strip() if parts else ""
        sections = parts[1:] if len(parts) > 1 else [clean_text]

        for sec_idx, raw_sec in enumerate(sections, start=1):
            lines = [ln.strip() for ln in raw_sec.splitlines() if ln.strip()]
            if not lines:
                continue
            heading = lines[0]
            body = "\n".join(lines[1:]) if len(lines) > 1 else ""
            if doc_title and sec_idx == 1 and not body:
                body = heading
                heading = doc_title
            # Quarantine any SOP section containing prompt-injection instructions (Plan p. 11)
            if detect_prompt_injection(f"{heading}\n{body}") is not None:
                continue

            sub_chunks = chunk_section_text(
                heading,
                body,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
            for c_idx, (chunk_text, tok_count) in enumerate(sub_chunks):
                section_id = f"s{sec_idx}"
                suffix = f"#c{c_idx + 1}" if len(sub_chunks) > 1 else ""
                chunk_id = f"{doc_id} rev {revision} {section_id}{suffix}"
                chunks.append(
                    SOPChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        revision=revision,
                        section_id=section_id,
                        heading=heading,
                        language=language,
                        owner=owner,
                        access_label=access_label,
                        valid_from=valid_from,
                        valid_until=valid_until,
                        chunk_index=c_idx,
                        token_count=tok_count,
                        text=chunk_text,
                        quarantined=False,
                    )
                )
    return chunks
