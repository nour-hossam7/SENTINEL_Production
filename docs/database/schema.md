# SENTINEL Production — Database Schema & Migrations (Person 3)

## 1. Database Strategy

- **Primary Production Database:** **PostgreSQL** (`postgresql+psycopg://...` via `psycopg` v3 and SQLAlchemy 2.x connection pooling).
- **Automated Testing:** Isolated per-test **SQLite** databases with `PRAGMA foreign_keys=ON` and full Alembic migration execution. SQLite is used strictly for isolated tests and is **not** assumed equivalent to PostgreSQL (PostgreSQL live-server validation remains deferred until a PostgreSQL instance is provisioned; offline PostgreSQL DDL generation is verified via `alembic -c backend/alembic.ini upgrade head --sql`).
- **Schema Evolution:** Managed exclusively via Alembic migrations in `backend/app/db/migrations/versions/` (`0001_initial_sentinel_backend` → `0002_add_cases_and_site_scope`; see [Migration Guide](migrations.md)).

## 2. Normalized Entity Inventory (17 Domain Tables)

| Table | Primary Key | Key Unique / Check Constraints | Key Foreign Keys | Key Indexes |
|---|---|---|---|---|
| `users` | `id` | `UNIQUE(username)`, `UNIQUE(email)` (plus nullable JSON `allowed_sites`) | — | `username`, `email` |
| `roles` | `id` | `UNIQUE(name)` | — | `name` |
| `permissions` | `id` | `UNIQUE(name)` | — | `name` |
| `user_roles` | `(user_id, role_id)` | `UNIQUE(user_id, role_id)` | `user_id -> users.id (CASCADE)`, `role_id -> roles.id (CASCADE)` | `role_id` |
| `role_permissions` | `(role_id, permission_id)` | `UNIQUE(role_id, permission_id)` | `role_id -> roles.id (CASCADE)`, `permission_id -> permissions.id (CASCADE)` | `permission_id` |
| `refresh_token_sessions` | `id` | `UNIQUE(token_jti)`, `UNIQUE(token_hash)` | `user_id -> users.id (CASCADE)` | `user_id`, `(user_id, is_revoked)`, `token_family_id` |
| `password_reset_tokens` | `id` | `UNIQUE(token_hash)` | `user_id -> users.id (CASCADE)` | `user_id`, `token_hash` |
| `cameras` | `id` | `UNIQUE(camera_id)` | — | `camera_id`, `status` |
| `track_segments` | `id` | `UNIQUE(segment_id)` | — | `segment_id`, `(camera_id, tracker_epoch, local_track_id)`, `(camera_id, start_sec, end_sec)`, `provisional_global_id` |
| `tracking_observations` | `id` | `UNIQUE(camera_id, tracker_epoch, frame_id, local_track_id, track_segment_id)` | `track_segment_id -> track_segments.segment_id (RESTRICT)` | `camera_id`, `frame_timestamp`, `track_segment_id`, `(camera_id, tracker_epoch, local_track_id)`, `(track_segment_id, frame_timestamp)` |
| `events` | `id` | `UNIQUE(event_id)`, `CHECK(review_state)`, `CHECK(quality_state)`, `CHECK(event_status)` | — | `event_id`, `event_type`, `camera_id`, `segment_id`, `(camera_id, event_type, created_at)`, `review_state`, `zone_id` |
| `cases` | `id` | `UNIQUE(case_id)`, `CHECK(status)`, `CHECK(priority)` | `assigned_to_id -> users.id (SET NULL)`, `created_by_id -> users.id (SET NULL)` | `case_id`, `site_id`, `status`, `(site_id, status)` |
| `case_events` | `(case_id, event_id)` | `UNIQUE(case_id, event_id)` | `case_id -> cases.case_id (CASCADE)`, `event_id -> events.event_id (CASCADE)` | `event_id` |
| `evidence` | `id` | `UNIQUE(evidence_id)`, `CHECK(status)` | `event_id -> events.event_id (CASCADE)` | `evidence_id`, `event_id`, `(camera_id, status)` |
| `review_records` | `id` | `CHECK(new_state)` | `event_id -> events.event_id (CASCADE)`, `reviewer_id -> users.id (SET NULL)` | `event_id`, `reviewer_id`, `(event_id, reviewed_at)` |
| `audit_logs` | `id` | Append-only enforced via ORM listeners | `actor_id -> users.id (SET NULL)` | `actor_id`, `action`, `created_at`, `(action, created_at)`, `(resource_type, resource_id)`, `correlation_id` |
| `outbox_events` | `id` | `UNIQUE(idempotency_key)`, `CHECK(status)` | — | `idempotency_key`, `(status, next_attempt_at)`, `(aggregate_type, aggregate_id)` |

## 3. Contract & Privacy Invariants

1. **No appearance embeddings stored:** `tracking_observations` intentionally omits `appearance_feature` / `feature` / `embedding` columns. Any appearance vector included in an ingestion payload is stripped before validation and persistence.
2. **Track identity scope preserved:** Every observation and segment records `(camera_id, tracker_epoch, local_track_id)` and `track_segment_id`; cross-camera or cross-epoch collisions on the same `segment_id` are rejected.
3. **Idempotent event ingestion:** `events.event_id` enforces uniqueness on deterministic Person 2 IDs (`evt-<rule_id>-<16hex>`). Replaying an identical event returns the existing row without creating duplicate `events` or `outbox_events` records.
4. **Human-in-the-loop identity default:** `events.identity_verified` and `track_segments.identity_verified` default to `false` and are forced to `false` on automated ingestion.
5. **Clock honesty:** `cameras.clock_sync_verified` defaults to `false`; `clock_uncertainty_ms` remains nullable when unmeasured.

## 4. Running Alembic Migrations

```bash
# Set PostgreSQL connection URL via environment variable
export SENTINEL_DATABASE_URL="postgresql+psycopg://sentinel_user:PASSWORD@localhost:5432/sentinel_db"

# Inspect generated PostgreSQL SQL without connecting to a live database
.venv/bin/alembic -c backend/alembic.ini upgrade head --sql

# Apply migrations to a live database
.venv/bin/alembic -c backend/alembic.ini upgrade head

# Roll back initial migration (staging/dev only)
.venv/bin/alembic -c backend/alembic.ini downgrade base
```
