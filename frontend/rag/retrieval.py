"""Bilingual (Arabic + English) Lexical BM25, Semantic Dense, and Hybrid RRF Retrieval.

Supports:
- Arabic orthographic normalization (alef/taa-marbuta/yaa/diacritics/tatweel/Arabic-Indic digits)
  and light prefix stripping so Arabic spelling variants retrieve accurately.
- Lexical Search: True BM25Okapi scoring over normalized tokens.
- Semantic Search: Deterministic multilingual dense vectors combining character n-gram subword
  TF-IDF vectors with a bilingual EN<->AR domain concept projection (enabling cross-lingual
  Arabic <-> English retrieval offline in <10ms), with optional Ollama /api/embed backend.
- Hybrid Search: Reciprocal Rank Fusion (RRF) + normalized weighted fusion combining Lexical + Semantic.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any, Optional
from urllib.parse import urlparse

import numpy as np
import requests

from .chunking import DEFAULT_SOP_DIR, SOPChunk, load_approved_sop_chunks


_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_ARABIC_DIGITS_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_ARABIC_ORTHO_MAP = str.maketrans("أإآٱىةؤئ", "اااايهوي")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_\u0600-\u06FF]+")

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "into", "about", "what", "when", "where", "how", "should", "does", "can", "must", "only",
    "في", "من", "على", "الى", "عن", "مع", "هذا", "هذه", "التي", "الذي", "هل", "ما", "كيف",
    "متى", "اين", "او", "ان", "لا", "لم", "لن", "كان", "تكون", "يجب", "عند", "بعد", "قبل",
})

# Bilingual EN <-> AR security & analytics concept clusters for cross-lingual dense semantics
_BILINGUAL_CONCEPTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("zone_dwell", (
        "zone_dwell", "dwell", "loiter", "lingering", "zone", "boundary", "threshold_seconds", "stay",
        "توقف", "مكوث", "بقاء", "منطقه", "منطقة", "الحدود", "مده", "مدة", "انتظار",
    )),
    ("aggregate_occupancy", (
        "aggregate_occupancy", "occupancy", "crowd", "headcount", "count", "active", "cooldown", "duplicate",
        "اشغال", "إشغال", "ازدحام", "عدد", "اشخاص", "أشخاص", "حشد", "تهدئه", "تهدئة", "مكرر",
    )),
    ("coverage_gap", (
        "coverage_gap", "coverage_gaps", "coverage", "gap", "outage", "disconnect", "disconnected", "offline",
        "unavailable", "dropped", "stall", "reconnect", "backoff", "worker",
        "فجوه", "فجوة", "فجوات", "تغطيه", "تغطية", "انقطاع", "منقطع", "غير متاح", "مفقود", "اعاده اتصال", "إعادة اتصال",
    )),
    ("camera_health", (
        "camerahealth", "health", "fresh", "stale", "telemetry", "fps", "latency", "degraded", "online",
        "صحه", "صحة", "كاميرا", "كاميرات", "متقادم", "متقادمه", "حديثه", "حديثة", "اطارات", "إطارات", "زمن الاستجابه",
    )),
    ("clock_sync", (
        "clock_sync_verified", "clock", "sync", "synchronization", "synchronized", "uncertainty", "timestamp",
        "timestamps", "ntp", "ptp", "playback", "offset",
        "تزامن", "ساعه", "ساعة", "ساعات", "عدم اليقين", "طابع زمني", "طوابع", "تشغيل متزامن", "الزمن", "توقيت",
    )),
    ("evidence_vms", (
        "evidence", "evidenceref", "vms", "recording", "clip", "expired", "pending", "available", "playback_reference",
        "دليل", "ادله", "أدلة", "مرجع", "تسجيل", "تسجيلات", "مقطع", "فيديو", "منتهي الصلاحيه", "منتهي", "متاح", "قيد التجهيز",
    )),
    ("track_linking", (
        "track", "tracks", "tracklet", "segment", "epoch", "tracker_epoch", "cross-camera", "handoff",
        "association", "candidate", "confirmed", "uncertain", "rejected", "false-merge", "merge", "unlinked",
        "مسار", "مسارات", "ربط", "مقطع", "مقاطع", "حقبه", "حقبة", "مرشح", "دمج", "تطابق", "منفصل", "انتقال",
    )),
    ("privacy_identity", (
        "privacy", "identity", "identity_verified", "facial", "biometric", "employee", "watchlist",
        "appearance_feature", "embedding", "embeddings", "pseudonymous", "prohibited",
        "خصوصيه", "خصوصية", "هويه", "هوية", "وجوه", "بيومتري", "موظفين", "تقييم اداء", "مظهر", "محظور", "مستعار",
    )),
    ("rbac_security", (
        "rbac", "role", "roles", "permission", "permissions", "mfa", "sso", "admin", "operator",
        "reviewer", "exporter", "viewer", "allowed_sites", "site_id", "deny-by-default", "authorization",
        "صلاحيه", "صلاحية", "صلاحيات", "دور", "ادوار", "أدوار", "مصادقه", "مصادقة", "مراجع", "مشغل", "موقع", "مواقع", "عزل",
    )),
    ("review_workflow", (
        "review", "checklist", "decision", "reason", "comment", "acknowledge", "adjudicate", "escalate", "escalation",
        "مراجعه", "مراجعة", "قائمه تحقق", "قائمة تحقق", "قرار", "سبب", "تعليق", "تصعيد", "تاكيد", "تأكيد", "رفض",
    )),
    ("case_retention", (
        "case", "cases", "priority", "legal_hold", "retention", "purge", "delete", "deletion", "audit", "audit_logs", "immutable",
        "حاله", "حالة", "حالات", "اولويه", "أولوية", "حفظ قانوني", "احتفاظ", "حذف", "تدقيق", "سجل", "سجلات", "غير قابل للتعديل",
    )),
    ("assistant_governance", (
        "assistant", "read-only", "citation", "citations", "abstain", "abstained", "rag", "sop", "llm", "draft", "timeline",
        "مساعد", "قراءه فقط", "قراءة فقط", "استشهاد", "مصدر", "مصادر", "امتناع", "يمتنع", "ملخص", "جدول زمني", "مسوده", "مسودة",
    )),
)


def detect_language(text: str) -> str:
    """Return 'ar' if Arabic script is present, else 'en'."""
    if not text:
        return "en"
    ar_chars = len(_ARABIC_RE.findall(text))
    latin_chars = len(re.findall(r"[a-zA-Z]", text))
    if ar_chars > 0 and ar_chars >= latin_chars * 0.25:
        return "ar"
    return "en"


def normalize_text(text: str) -> str:
    """Normalize English and Arabic text (diacritics, tatweel, alef/taa/yaa, Arabic-Indic digits)."""
    if not text:
        return ""
    s = _ARABIC_DIACRITICS_RE.sub("", text.lower())
    s = s.translate(_ARABIC_DIGITS_MAP).translate(_ARABIC_ORTHO_MAP)
    return s


def _light_stem_arabic(tok: str) -> str:
    if not _ARABIC_RE.search(tok) or len(tok) <= 3:
        return tok
    for prefix in ("وال", "بال", "كال", "فال", "لل", "ال"):
        if tok.startswith(prefix) and len(tok) - len(prefix) >= 3:
            tok = tok[len(prefix) :]
            break
    if len(tok) >= 5 and tok[0] in ("و", "ف", "ب", "ل"):
        tok = tok[1:]
    for suffix in ("ات", "ون", "ين", "ها", "هم", "ان"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            tok = tok[: -len(suffix)]
            break
    return tok


def tokenize(text: str) -> list[str]:
    """Tokenize and lightly normalize English + Arabic tokens."""
    norm = normalize_text(text)
    raw = _TOKEN_RE.findall(norm)
    out: list[str] = []
    for tok in raw:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        stemmed = _light_stem_arabic(tok)
        if stemmed and stemmed not in _STOPWORDS:
            out.append(stemmed)
            if stemmed != tok:
                out.append(tok)
    return out


def _char_ngrams(text: str, n: int = 3) -> list[str]:
    norm = re.sub(r"\s+", " ", normalize_text(text)).strip()
    if len(norm) < n:
        return [norm] if norm else []
    return [norm[i : i + n] for i in range(len(norm) - n + 1)]


def _concept_vector(text: str) -> np.ndarray:
    """Project English or Arabic text into a shared bilingual security concept vector."""
    norm = normalize_text(text)
    toks = set(tokenize(text))
    vec = np.zeros(len(_BILINGUAL_CONCEPTS), dtype=np.float32)
    for idx, (_name, terms) in enumerate(_BILINGUAL_CONCEPTS):
        hits = 0.0
        for term in terms:
            t_norm = normalize_text(term)
            if " " in t_norm:
                if t_norm in norm:
                    hits += 1.5
            else:
                t_stem = _light_stem_arabic(t_norm)
                if t_norm in toks or t_stem in toks or (len(t_norm) >= 4 and t_norm in norm):
                    hits += 1.0
        if hits > 0:
            vec[idx] = math.log1p(hits)
    return vec


def _hash_ngram_vector(text: str, dim: int = 256) -> np.ndarray:
    """Deterministic hashed character 3-gram subword dense vector (captures Arabic/English morphology)."""
    vec = np.zeros(dim, dtype=np.float32)
    for ng in _char_ngrams(text, n=3):
        h = 2166136261
        for ch in ng:
            h ^= ord(ch)
            h = (h * 16777619) & 0xFFFFFFFF
        vec[h % dim] += 1.0
    if vec.any():
        vec = np.log1p(vec)
    return vec


def _embed_text_offline(text: str) -> np.ndarray:
    """Combine bilingual concept projection (cross-lingual) + subword hashed n-gram vector."""
    c_vec = _concept_vector(text)
    s_vec = _hash_ngram_vector(text, dim=256)
    c_norm = float(np.linalg.norm(c_vec))
    s_norm = float(np.linalg.norm(s_vec))
    if c_norm > 1e-8:
        c_vec = c_vec / c_norm
    if s_norm > 1e-8:
        s_vec = s_vec / s_norm
    # Weight shared bilingual concept space higher for strong EN<->AR cross-lingual semantics
    combined = np.concatenate([c_vec * 0.78, s_vec * 0.62]).astype(np.float32)
    norm = float(np.linalg.norm(combined))
    return combined / norm if norm > 1e-8 else combined


def _embed_text_ollama(text: str) -> Optional[np.ndarray]:
    url = os.getenv("SENTINEL_EMBED_URL", "").strip()
    model = os.getenv("SENTINEL_EMBED_MODEL", "").strip()
    if not url or not model:
        return None
    if urlparse(url).hostname not in ("127.0.0.1", "localhost"):
        return None
    try:
        resp = requests.post(url, json={"model": model, "input": text[:2000]}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        emb = data.get("embeddings", [data.get("embedding")])[0]
        arr = np.asarray(emb, dtype=np.float32)
        n = float(np.linalg.norm(arr))
        return arr / n if n > 1e-8 else None
    except Exception:
        return None


@dataclass
class RetrievalHit:
    chunk: SOPChunk
    score: float
    lexical_score: float
    semantic_score: float
    hybrid_score: float

    def to_source_dict(self) -> dict[str, Any]:
        return {
            "id": self.chunk.chunk_id,
            "source_type": "procedure_guidance",
            "doc_id": self.chunk.doc_id,
            "revision": self.chunk.revision,
            "section_id": self.chunk.section_id,
            "heading": self.chunk.heading,
            "language": self.chunk.language,
            "valid_until": self.chunk.valid_until,
            "score": round(self.score, 4),
            "lexical_score": round(self.lexical_score, 4),
            "semantic_score": round(self.semantic_score, 4),
            "hybrid_score": round(self.hybrid_score, 4),
            "text": self.chunk.text,
        }


class HybridSOPRetriever:
    """Indexes approved SOP chunks for Lexical (BM25), Semantic (Dense), and Hybrid (RRF) search."""

    def __init__(
        self,
        chunks: Optional[list[SOPChunk]] = None,
        *,
        root: str | Path = DEFAULT_SOP_DIR,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 60,
    ):
        self.chunks: list[SOPChunk] = list(chunks) if chunks is not None else load_approved_sop_chunks(root)
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self._doc_tokens: list[list[str]] = [tokenize(c.text) for c in self.chunks]
        self._doc_tf: list[dict[str, int]] = []
        self._df: dict[str, int] = {}
        for toks in self._doc_tokens:
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._doc_tf.append(tf)
            for t in tf:
                self._df[t] = self._df.get(t, 0) + 1
        self._avgdl = (
            sum(len(t) for t in self._doc_tokens) / max(1, len(self._doc_tokens))
            if self._doc_tokens
            else 1.0
        )

        # Build dense semantic embedding matrix
        self._use_ollama_embed = bool(os.getenv("SENTINEL_EMBED_URL") and os.getenv("SENTINEL_EMBED_MODEL"))
        self._embeddings: list[np.ndarray] = []
        for c in self.chunks:
            vec = _embed_text_ollama(c.text) if self._use_ollama_embed else None
            if vec is None:
                vec = _embed_text_offline(c.text)
            self._embeddings.append(vec)

    def _bm25_scores(self, query: str) -> list[float]:
        q_toks = tokenize(query)
        n_docs = len(self.chunks)
        if not q_toks or n_docs == 0:
            return [0.0] * n_docs
        scores = [0.0] * n_docs
        for idx, tf in enumerate(self._doc_tf):
            dl = max(1, len(self._doc_tokens[idx]))
            s = 0.0
            for qt in set(q_toks):
                freq = tf.get(qt, 0)
                if freq == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                s += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-8)
            scores[idx] = s
        return scores

    def _semantic_scores(self, query: str) -> list[float]:
        if not self.chunks:
            return []
        q_vec = _embed_text_ollama(query) if self._use_ollama_embed else None
        if q_vec is None:
            q_vec = _embed_text_offline(query)
        scores: list[float] = []
        for doc_vec in self._embeddings:
            if doc_vec.shape != q_vec.shape:
                scores.append(0.0)
            else:
                scores.append(max(0.0, float(np.dot(q_vec, doc_vec))))
        return scores

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 3,
        language: Optional[str] = None,
        min_score: float = 0.08,
    ) -> list[RetrievalHit]:
        """Retrieve ranked SOP chunks using 'lexical', 'semantic', or 'hybrid' mode."""
        if not self.chunks or not (query or "").strip():
            return []

        norm_mode = (mode or "hybrid").strip().lower()
        q_lang = language or detect_language(query)
        lex_raw = self._bm25_scores(query)
        sem_raw = self._semantic_scores(query)

        max_lex = max(lex_raw) if lex_raw else 0.0
        # Calibrated saturation denominator prevents a single weak stray token from normalizing to 1.0
        lex_denom = max(max_lex, 8.0)
        lex_norm = [s / lex_denom for s in lex_raw]

        # Reciprocal Rank Fusion over lexical and semantic rankings
        lex_order = sorted(range(len(self.chunks)), key=lambda i: -lex_raw[i])
        sem_order = sorted(range(len(self.chunks)), key=lambda i: -sem_raw[i])
        lex_rank = {idx: r + 1 for r, idx in enumerate(lex_order)}
        sem_rank = {idx: r + 1 for r, idx in enumerate(sem_order)}

        hits: list[RetrievalHit] = []
        for idx, chunk in enumerate(self.chunks):
            l_score = lex_raw[idx]
            s_score = sem_raw[idx]
            # RRF + weighted continuous score fusion (with slight bonus for matching query language
            # when both EN and AR translations exist, while still allowing cross-lingual hits!)
            rrf = (1.0 / (self.rrf_k + lex_rank[idx])) + (1.0 / (self.rrf_k + sem_rank[idx]))
            lang_bonus = 0.04 if chunk.language == q_lang else 0.0
            has_signal = (l_score >= 3.2) or (s_score >= 0.34) or (l_score >= 1.5 and s_score >= 0.28)
            if not has_signal:
                h_score = 0.0
            else:
                h_score = 0.45 * lex_norm[idx] + 0.55 * s_score + 0.15 * rrf + lang_bonus

            if norm_mode == "lexical":
                active_score = l_score
                passes = l_score >= 2.5
            elif norm_mode == "semantic":
                active_score = s_score + (0.02 if chunk.language == q_lang else 0.0)
                passes = s_score >= max(min_score, 0.34)
            else:
                active_score = h_score
                passes = has_signal and h_score >= max(min_score, 0.22)

            if passes:
                hits.append(
                    RetrievalHit(
                        chunk=chunk,
                        score=active_score,
                        lexical_score=l_score,
                        semantic_score=s_score,
                        hybrid_score=h_score,
                    )
                )

        hits.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return hits[: max(1, int(top_k))]
