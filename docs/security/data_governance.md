# SENTINEL Production — Data Governance, Privacy & Future AI Assistant Boundary

## 1. Transient Appearance Features & Biometric Prohibition

- **`appearance_feature` is strictly ephemeral:** Person 1/2 appearance descriptors (`hsv`, `resnet18`, optional local `onnx`) exist only in volatile memory during association scoring.
- **Database & API exclusion:** Neither `tracking_observations` nor any other ORM table defines an `appearance_feature`, `feature`, or `embedding` column (enforced by automated schema tests). `IngestionService` strips `appearance_feature` before validation; `sanitize_value()` scrubs it from structured logs, audit logs, and event exports.
- **No automated identity claims:** `events.identity_verified` and `track_segments.identity_verified` default to `false` and are forced to `false` on automated ingestion. Cross-camera links and local track IDs are provisional hypotheses requiring human review.

## 2. Clock Synchronization & Media Honesty

- `cameras.clock_sync_verified` defaults to `false` (`clock_alignment_method="host_wall_clock_unverified"`). Downstream consumers must not assume UTC camera alignment unless NTP/PTP synchronization has been empirically verified.
- `EvidenceRef` never fabricates playable URLs. Missing recordings, pending exports, or expired TTLs (`expires_at <= now` UTC) return `available: false` and `playback_reference: null`.

## 3. Data Retention & Deletion Controls

- **Local offline runs:** Managed via `scripts/cleanup_runs.py --older-than-days <N>` (dry-run by default; requires explicit `--execute`).
- **Live bridge snapshots:** Bounded in-memory gap histories (max 200 records) prevent unbounded growth; preview images are opt-in and subject to site retention approval.
- **PostgreSQL event, case, evidence, and session retention:**
  - `refresh_token_sessions` and `password_reset_tokens` carry explicit `expires_at` and revocation/usage timestamps for periodic pruning.
  - `evidence` records carry `expires_at` TTLs enforced automatically at read time.
  - `audit_logs` are **append-only** through normal application workflows (ORM `before_update` / `before_delete` hooks raise `AuditLogImmutabilityError`); archival or legal-hold purging must follow approved DBA governance outside the web API.
  - Production database retention schedules and encrypted off-host backup retention (recommended 30-day logical snapshots) are documented in [Backup & Recovery](../operations/backup_and_recovery.md).

## 4. Future Person 4 Read-Only AI / RAG Assistant Boundary (Not Yet Implemented)

When Person 4 implements the optional read-only AI/RAG assistant, it **must** operate strictly within these backend-enforced boundaries:

1. **Read-only access only:** The assistant must NEVER invoke write/mutation endpoints (`POST /events/{id}/review`, `POST/PATCH /cases`, `POST/PATCH/DELETE /users`, `PUT /roles`, `POST /outbox/{id}/replay`).
2. **No raw footage or appearance embeddings:** The assistant must NEVER access raw video frames, still images, RTSP streams, internal `storage_key` paths, or appearance embeddings.
3. **Strict site & case permission inheritance:** Every retrieval call made on behalf of a user must pass that user's Bearer token (or identically scoped permissions + `allowed_sites`) so unauthorized sites or cases cannot be retrieved.
4. **Grounded citations only:** Responses must cite approved, versioned SOP documents and authorized reviewed event/case IDs (`event_id`, `case_id`, `rule_version`) and refuse unsupported factual claims.
5. **Deterministic review resilience:** Disabling or losing the AI/RAG assistant must NEVER degrade the deterministic REST API review workflow (`/api/v1/events`, `/cases`, `/reviews`, `/evidence`).

## 5. Licensing & Dataset Provenance

- **Ultralytics (`ultralytics==8.4.235`, `models/yolo11n.pt`, `BYTETracker`):** AGPL-3.0 or Ultralytics Enterprise license (`https://www.ultralytics.com/license`). Commercial deployment requires licensing review.
- **CITIC-MTMC (`data/CITIC/`):** Video recordings are CC BY-NC-SA 4.0 (non-commercial research only; never approved for commercial deployment without replacement footage). Dataset scripts are MIT.
- **Model provenance:** Recorded in `configs/model_manifest.json` (`models/yolo11n.pt` SHA-256 `0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1`, gitignored, never auto-downloaded).
