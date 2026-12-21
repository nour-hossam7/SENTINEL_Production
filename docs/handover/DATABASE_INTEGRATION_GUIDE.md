# SENTINEL Production — Database Integration Guide (Person 4)

This guide explains the authoritative Person 3 relational data model (17 domain tables + `alembic_version`), enums, state transitions, and local setup for Person 4 developers.

> **Access Rule for Person 4:** Frontend, Dashboard, and RAG/AI services should consume data through the **authenticated REST API (`/api/v1/*`)**, not by writing directly to PostgreSQL tables. Direct database access bypasses server-side RBAC, site/case isolation, evidence path validation, audit logging, and transactional outbox guarantees.

---

## 1. Entity Relationship Diagram

```mermaid
erDiagram
  users ||--o{ user_roles : has
  roles ||--o{ user_roles : assigned_to
  roles ||--o{ role_permissions : grants
  permissions ||--o{ role_permissions : granted_by
  users ||--o{ refresh_token_sessions : owns
  users ||--o{ password_reset_tokens : requests
  users ||--o{ review_records : submits
  users ||--o{ audit_logs : performs
  users ||--o{ cases : creates_or_assigned

  track_segments ||--o{ tracking_observations : contains
  events ||--o{ evidence : references
  events ||--o{ review_records : reviewed_by
  cases ||--o{ case_events : links
  events ||--o{ case_events : belongs_to
```

*(Note: `cameras` links logically by `camera_id` string across `track_segments`, `tracking_observations`, `events`, and `evidence` so observations/events from unregistered or live-bridge cameras can still be ingested safely without dropping telemetry. `outbox_events` links logically via `(aggregate_type, aggregate_id)`.)*

---

## 2. Core Tables & Key Fields

| Table | Authoritative Purpose | Key Identifiers / Constraints |
|---|---|---|
| `users` | Accounts, Argon2id `password_hash`, lockout counters, encrypted MFA secret & recovery hashes, `allowed_sites` (nullable JSON site scope) | PK `id`; `UNIQUE(username)`, `UNIQUE(email)` |
| `roles`, `permissions`, `user_roles`, `role_permissions` | 5 baseline RBAC roles (`Admin`, `Operator`, `Reviewer`, `Exporter`, `Viewer`) and 21 permissions | `UNIQUE(roles.name)`, `UNIQUE(permissions.name)` |
| `refresh_token_sessions` | Rotating refresh sessions with family-level replay revocation | `UNIQUE(token_jti)`, `UNIQUE(token_hash)`, index `(user_id, is_revoked)` |
| `password_reset_tokens` | Single-use SHA-256 hashed password reset tokens with expiry | `UNIQUE(token_hash)` |
| `cameras` | Camera registry, sanitized config JSON, latest `health_snapshot`, `clock_sync_verified` (default `false`), `clock_uncertainty_ms` | `UNIQUE(camera_id)` |
| `track_segments` | Camera/epoch-scoped local track segments (`ObservationSegment`), `provisional_global_id`, `identity_verified` (default `false`) | `UNIQUE(segment_id)`, index `(camera_id, tracker_epoch, local_track_id)` |
| `tracking_observations` | Canonical `TrackingObservation` rows (**zero `appearance_feature` columns**) | `UNIQUE(camera_id, tracker_epoch, frame_id, local_track_id, track_segment_id)`, FK `track_segment_id -> track_segments.segment_id` |
| `events` | Deterministic `RuleEvent` rows (`evt-<rule_id>-<16hex>`), `site_id`, `observed_interval`, coverage gaps, `review_state`, `identity_verified` (default `false`) | `UNIQUE(event_id)`, check constraints on `review_state`, `quality_state`, `event_status` |
| `cases` | Site-scoped investigation cases (`case_id`, `title`, `site_id`, `status`, `priority`, `assigned_to_id`, `created_by_id`) | `UNIQUE(case_id)`, check constraints on `status`, `priority`, FKs to `users.id (SET NULL)` |
| `case_events` | Many-to-many join table linking `cases.case_id` to `events.event_id` | `UNIQUE(case_id, event_id)`, FKs with `CASCADE` |
| `evidence` | `EvidenceRef` metadata (`storage_key` internal only; never leaked), `clip_interval`, `status`, `expires_at` | `UNIQUE(evidence_id)`, FK `event_id -> events.event_id (CASCADE)` |
| `review_records` | Immutable history of human review transitions (`previous_state -> new_state`, `reviewer_username`, `note`, `identity_verified_set`) | FK `event_id -> events.event_id (CASCADE)`, `reviewer_id -> users.id (SET NULL)` |
| `audit_logs` | Append-only security & admin audit trail (ORM blocks UPDATE/DELETE) | Indexes on `(action, created_at)`, `(resource_type, resource_id)`, `correlation_id` |
| `outbox_events` | Transactional outbox queue with exponential backoff & `dead_letter` state | `UNIQUE(idempotency_key)`, index `(status, next_attempt_at)` |

---

## 3. Enumerations & State Transitions

- **`events.review_state` / `review_records.new_state`:** `pending` | `confirmed` | `rejected` | `uncertain`.
  - Automated ingestion always initializes to `pending` (or validated initial review state) with `identity_verified = false`.
  - Authorized `Reviewer` / `Admin` users transition between states via `POST /api/v1/events/{id}/review`, appending an immutable `review_records` row and an `audit_logs` row plus an `outbox_events` notification in one transaction.
- **`cases.status`:** `open` | `in_review` | `closed` | `archived`.
- **`cases.priority`:** `low` | `medium` | `high` | `critical`.
- **`events.quality_state`:** `valid` | `degraded` | `partial` | `unavailable`.
- **`events.event_status`:** `active` | `closed` | `incomplete`.
- **`evidence.status`:** `available` | `pending` | `unavailable` | `expired`.
  - When `expires_at <= now` (UTC), the API automatically resolves the record as `expired` (`available: false`, `playback_reference: null`).
- **`outbox_events.status`:** `pending` → `processing` → `delivered` (or `failed` with exponential backoff → `dead_letter` after `max_attempts`, replayable by `Admin` via `POST /api/v1/outbox/{id}/replay`).

---

## 4. Timestamps, Site Scope & RAG Privacy Boundary

- **Timestamps:** All database `DateTime(timezone=True)` columns store UTC timestamps; API responses serialize ISO-8601 UTC strings. Camera `observed_interval` offsets are in seconds relative to source media unless `start_at`/`end_at` UTC timestamps are supplied.
- **Site & Case Scoping:** Events and cases carry `site_id` (default `"default"`). Non-admin users with a non-null `users.allowed_sites` list are enforced server-side across `/api/v1/cases`, `/api/v1/events`, `/api/v1/events/export`, `/api/v1/events/{id}/review`, and `/api/v1/evidence/*` (`403 site_access_denied` on unauthorized sites).
- **RAG / AI Assistant Privacy Rule (Person 4):** Never index `password_hash`, `mfa_secret_encrypted`, tokens, raw RTSP URLs, or appearance embeddings (which are never stored in the DB). Index only explicitly permitted, non-sensitive SOP documents and authorized event/case metadata summaries.

---

## 5. Local Development Setup & Migrations

```bash
# 1. Local SQLite dev database (fast onboarding without PostgreSQL)
export SENTINEL_ENV=development
export SENTINEL_DATABASE_URL="sqlite:///./live_output/sentinel_dev.sqlite3"
mkdir -p live_output
.venv/bin/alembic -c backend/alembic.ini upgrade head
.venv/bin/python -m backend.app.db.bootstrap_dev

# 2. PostgreSQL database (staging / production target)
export SENTINEL_DATABASE_URL="postgresql+psycopg://sentinel_user:PASSWORD@localhost:5432/sentinel_db"
.venv/bin/alembic -c backend/alembic.ini upgrade head
```

> **Note:** SQLite is convenient for local development and isolated automated tests, but does **not** prove live PostgreSQL runtime behavior (connection pooling, MVCC locking, backup/restore). Always verify against a real PostgreSQL instance before production deployment.
