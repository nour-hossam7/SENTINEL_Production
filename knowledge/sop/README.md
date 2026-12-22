# Approved SOP Library (`knowledge/sop/`)

This folder holds owner-approved, versioned SENTINEL Standard Operating Procedures (SOPs) in **English** and **Arabic**, indexed by the Person 4 Hybrid RAG pipeline (`frontend/rag/`).

## Governance Rules (Technical Plan pp. 9–11)
- Every document listed in `manifest.json` MUST carry: `id`, `revision`, `language`, `title`, `owner`, `access_label`, `valid_from`, `valid_until`, `status`, `approved`, and `file`.
- Only documents with `"approved": true`, `"status": "approved"`, and `valid_from <= now <= valid_until` are indexed.
- Withdrawn (`SOP-OLD-000`) and expired (`SOP-EXP-004`) entries are intentionally included in the manifest to verify that the ingestion pipeline strictly excludes them from active retrieval.
- Sections begin with `## ` Markdown headings and are chunked into 300–500-token chunks while preserving Document IDs, revisions, and section headings.
