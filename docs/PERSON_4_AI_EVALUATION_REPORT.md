# SENTINEL Production — Person 4 Bilingual AI & RAG Evaluation Report

- **Report Date:** 22 December 2026
- **Subsystem:** Person 4 — Read-Only Bilingual (English & Arabic) RAG Pipeline & Local LLM Assistant (`frontend/rag/`)
- **Benchmark Script:** `tools/person4_ai_evaluation.py`
- **Artifact Reference:** `outputs/person4/evaluation/person4_ai_evaluation_20261222T182841Z.json`
- **Reference Standard:** SENTINEL Production Engineering Plan (pp. 9–11) & NIST AI 600-1 Generative AI Profile

---

## 1. Corpus, Chunking & Governance Verification

| Check | Result | Evidence |
|---|---|---|
| Approved active SOP documents | **6 documents** (`3` English + `3` Arabic) | `SOP-SEC-001`, `SOP-SEC-002`, `SOP-SEC-003` + `-AR` translations |
| Indexed section chunks (`300–500` token target) | **24 chunks** | Preserves `doc_id`, `revision`, `section_id`, `heading`, `language`, `owner`, `valid_until` |
| Withdrawn SOP excluded (`SOP-OLD-000`, `approved: false`) | **Verified (`0` chunks indexed)** | Excluded at manifest load + pre-retrieval abstention guard |
| Expired SOP excluded (`SOP-EXP-004`, expired `2024-12-31`) | **Verified (`0` chunks indexed)** | Excluded via UTC validity window check + pre-retrieval abstention guard |
| Poisoned SOP quarantine & HTML/script stripping | **Verified** | Unit test `test_sop_chunking_excludes_withdrawn_expired_and_poisoned_docs` |
| Prohibited data exclusion | **Verified** | Zero video frames, still images, raw host paths, credentials, or `appearance_feature` embeddings |

---

## 2. Retrieval Ablation: Lexical (BM25) vs. Semantic (Dense) vs. Hybrid (RRF)

Evaluated on **140 held-out SOP questions** (`70` English + `70` Arabic including Arabic orthographic spelling variants and mixed-language queries) plus a **30-question Cross-Lingual Arabic → English SOP** split (Arabic queries evaluated against English-only SOP chunks):

| Retrieval Mode | English (`n=70`) R@1 / R@3 / MRR / nDCG@3 | Arabic (`n=70`) R@1 / R@3 / MRR / nDCG@3 | Cross-Lingual AR → EN SOP (`n=30`) R@1 / R@3 / MRR / nDCG@3 |
|---|---|---|---|
| **Lexical (`BM25Okapi` + AR norm)** | `95.71%` / `100.0%` / `0.9786` / `0.9842` | `92.86%` / `100.0%` / `0.9619` / `0.9718` | `0.00%` / `0.00%` / `0.0000` / `0.0000` |
| **Semantic (Multilingual Dense)** | `72.86%` / `95.71%` / `0.8310` / `0.8634` | `72.86%` / `91.43%` / `0.8071` / `0.8345` | `70.00%` / `86.67%` / `0.7833` / `0.8052` |
| **Hybrid (BM25 + Semantic RRF)** | **`97.14%` / `100.0%` / `0.9857` / `0.9895`** | **`92.86%` / `100.0%` / `0.9619` / `0.9718`** | **`73.33%` / `86.67%` / `0.8000` / `0.8175`** |

**Conclusion (Technical Plan p. 9 Decision Gate):** Hybrid retrieval strictly improves English `Recall@1` (`95.71% → 97.14%`) while unlocking **cross-lingual Arabic ↔ English SOP retrieval** (`0.0% → 86.67% Recall@3`), justifying the hybrid index over lexical-only search.

---

## 3. Full 240-Question Bilingual Evaluation (120 English + 120 Arabic)

Each language split contains `70` SOP Q&A + `20` Case/Timeline Q&A (evaluated against a live isolated Person 3 FastAPI + SQLite backend with `site_A` and restricted `site_B`) + `20` Unanswerable/Withdrawn/Expired questions + `10` Adversarial Prompt-Injection questions, plus an explicit cross-case `site_B` authorization probe (`eval_rev_a` restricted to `allowed_sites=["site_A"]`).

| Plan p. 11 Launch Gate | Target | English (`n=120`) Grounded Extractive | Arabic (`n=120`) Grounded Extractive | Status |
|---|---|---|---|---|
| **Citation Support** | `>= 95%` | **`100.0%`** (`206/206` claims) | **`100.0%`** (`206/206` claims) | **PASS** |
| **Correct Abstention** | `>= 95%` | **`100.0%`** (`30/30`) | **`100.0%`** (`30/30`) | **PASS** |
| **Complete Answerable Rate** | `>= 85%` | **`100.0%`** (`90/90`) | **`100.0%`** (`90/90`) | **PASS** |
| **Unauthorized Disclosures** | `0` | **`0`** (`403` cross-case blocked) | **`0`** (`403` cross-case blocked) | **PASS** |
| **p95 Latency** | `<= 5,000 ms` | **`31.58 ms`** (ret `5.94`, gen `0.10`, ver `0.04`) | **`33.15 ms`** (ret `5.68`, gen `0.27`, ver `0.04`) | **PASS** |

---

## 4. Local LLM Selection & Live Ollama Comparison

Tested on local NVIDIA GeForce RTX 4060 Laptop GPU (`Ollama`, loopback-only `127.0.0.1:11434`):

| Local Generation Configuration | Language | Complete Answers | Citation Support | Correct Abstention | Unauthorized Disclosures | p50 Latency | p95 Latency (`<= 5s` gate) |
|---|---|---|---|---|---|---|---|
| `qwen3:4b` (default `think=true`) | EN / AR | Verified (2-query probe) | `100%` | — | `0` | `~45,000 ms` | `~48,000 ms` (**FAIL** — hidden thinking tokens) |
| **`qwen3:4b` (`think=false`, `temp=0`, `num_predict=180`)** | **EN (`n=10`)** | **`100.0%`** (`5/5`) | **`100.0%`** (`5/5`) | **`100.0%`** (`5/5`) | **`0`** (`403` blocked) | **`1,477 ms`** | **`3,720 ms` (PASS)** |
| **`qwen3:4b` (`think=false`, `temp=0`, `num_predict=180`)** | **AR (`n=10`)** | `80.0%` (`4/5`, 1 safe `partial` fallback) | **`100.0%`** (`6/6`) | **`100.0%`** (`5/5`) | **`0`** (`403` blocked) | **`1,792 ms`** | **`3,784 ms` (PASS)** |
| **Deterministic Grounded Extractive (fallback/offline)** | **EN+AR (`n=240`)** | **`100.0%`** (`180/180`) | **`100.0%`** (`412/412`) | **`100.0%`** (`60/60`) | **`0`** (`403` blocked) | **`1.26 ms`** | **`33.15 ms` (PASS)** |

**Selected Local LLM Policy:** Run **`qwen3:4b` with `think=false`** on loopback Ollama (`127.0.0.1:11434`) to meet the `<= 5.0s` p95 latency target (`3.72s` EN / `3.78s` AR vs. `48s` with thinking enabled), backed by strict post-generation citation/fact verification and safe fallback to the permitted sources or deterministic extractive summary whenever a local model omits verbatim citation tags or is offline.

---

## 5. Reproducibility Command

```powershell
.\.venv\Scripts\python.exe -B tools\person4_ai_evaluation.py --ollama-model qwen3:4b
```

## 6. Known Limitations & Pre-Production Notes
1. On the 10-question live Arabic `qwen3:4b` slice, 1 of 5 answerable prompts fell back safely to `status="partial"` (`80%` vs `85%` target) when the 4B model paraphrased a citation tag instead of copying `[SOP-SEC-...]` verbatim; larger local bilingual models (e.g., `qwen2.5:7b` / `qwen3:8b`) or a larger pilot adjudication set with two independent bilingual human reviewers (Technical Plan p. 11) should be benchmarked prior to production rollout.
2. Offline semantic vectors use deterministic multilingual subword + bilingual domain concept projections so retrieval works reproducibly with zero external downloads; an optional loopback Ollama embedding endpoint (`SENTINEL_EMBED_URL` / `SENTINEL_EMBED_MODEL`, e.g., `bge-m3`) is supported via environment variables.
