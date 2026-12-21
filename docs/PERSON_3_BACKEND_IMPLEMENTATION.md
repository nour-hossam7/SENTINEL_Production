# Person 3 — Backend, Database, VMS Integration & Security Implementation Guide

- **Branch:** `feature/person-3-backend-security`
- **Scope:** Modular FastAPI backend (`backend/`), normalized PostgreSQL/SQLAlchemy 2.x schema & Alembic migrations, Argon2id/JWT/MFA/OIDC security, server-side RBAC, Person 1 & Person 2 integration adapters, VMS abstraction + mock adapter, secure evidence metadata, append-only audit logging, transactional outbox worker, and PostgreSQL backup/recovery tooling.

---

## 1. Quickstart: Installation, Migrations & Startup

```bash
# 1. Install backend dependencies alongside existing Person 1 & 2 environment
.venv/bin/pip install -r requirements-backend.txt
.venv/bin/pip check

# 2. Configure environment variables (copy .env.example -> .env; never commit .env)
cp .env.example .env
# Edit .env with PostgreSQL URL and a strong >=32-char SENTINEL_JWT_SECRET_KEY

# 3. Inspect or apply Alembic migrations
.venv/bin/alembic -c backend/alembic.ini upgrade head --sql   # PostgreSQL DDL preview
.venv/bin/alembic -c backend/alembic.ini upgrade head         # Apply to live DB

# 4. Run the FastAPI backend server
.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 5. Run the isolated Transactional Outbox worker (separate process)
.venv/bin/python -m backend.app.workers.outbox_worker          # Continuous loop
.venv/bin/python -m backend.app.workers.outbox_worker --once   # Single bounded batch
```

OpenAPI interactive docs are served at `/api/v1/docs` and `/api/v1/openapi.json`.

---

## 2. Implemented Subsystems

1. **Modular FastAPI Architecture** ([backend_architecture.md](architecture/backend_architecture.md)):
   - Clean separation of `core/`, `middleware/`, `db/`, `models/`, `schemas/`, `repositories/`, `services/`, `integrations/vms/`, `workers/`, and `api/v1/endpoints/`.
   - Centralized domain exception handlers (`SentinelError` hierarchy) and `X-Request-ID` correlation middleware with structured JSON logging and sensitive-data scrubbing.
2. **Normalized Relational Schema & Migrations** ([schema.md](database/schema.md)):
   - 15 normalized tables (`users`, `roles`, `permissions`, `user_roles`, `role_permissions`, `refresh_token_sessions`, `password_reset_tokens`, `cameras`, `track_segments`, `tracking_observations`, `events`, `evidence`, `review_records`, `audit_logs`, `outbox_events`) managed by Alembic revision `0001_initial_sentinel_backend`.
   - Zero `appearance_feature` columns anywhere in the database.
3. **Authentication, MFA, OIDC SSO & RBAC** ([authentication_and_authorization.md](security/authentication_and_authorization.md)):
   - Argon2id password hashing, password policy, login failure lockout, JWT access tokens, rotating refresh tokens with family-wide replay revocation, password change/reset, Fernet-encrypted TOTP MFA + SHA-256 recovery codes, provider-independent OIDC PKCE (`S256`) adapter (honestly reporting deferred/unconfigured when no external IdP is set), and deny-by-default server-side RBAC across `Admin`, `Operator`, `Reviewer`, and `Viewer`.
4. **Person 1 & Person 2 Integration** (`backend/app/services/ingestion_service.py`, `camera_service.py`, `review_service.py`):
   - Validates incoming observations via `multi_camera_intelligence.validate_observation_contract`, strips `appearance_feature`, preserves `(camera_id, tracker_epoch, local_track_id)` and `track_segment_id` scope.
   - Enforces deterministic Person 2 event IDs (`evt-<rule_id>-<16hex>`) via `make_idempotent_event_id()` with idempotent replay (`201` created vs. `200` replay, zero duplicate rows/outbox records).
   - Preserves `identity_verified: false` on automated ingestion and uses `normalize_review_state()` / `update_review_state()` for human reviews.
   - Reads `bridge_status.json` via `video_processing.assess_health_freshness()` (preserving `clock_sync_verified=false`) and legacy `events.sqlite3` (`event_log`) in read-only mode without modifying or blocking Person 1/2 modules.
5. **VMS Integration Layer** ([vms_integration.md](integrations/vms_integration.md)):
   - Abstract `VMSAdapter`, deterministic `MockVMSAdapter`, and `UnconfiguredVMSAdapter` fallback via `create_vms_adapter()`.
6. **Secure Evidence Lifecycle** (`backend/app/services/evidence_service.py`):
   - Strict relative storage-key path validation preventing path traversal, absolute OS paths, null bytes, and URL injection.
   - Never leaks host OS paths and never fabricates playback URLs when `status == "unavailable"` or backing media does not exist.
7. **Append-Only Audit Logging** (`backend/app/services/audit_service.py`, `models/reliability.py`):
   - ORM `before_update` and `before_delete` hooks block mutation/deletion (`AuditLogImmutabilityError`); API exposes read-only `GET /api/v1/audit-logs` (`audit:read`).
   - Automatically scrubs passwords, JWT secrets, refresh tokens, RTSP credentials, and appearance embeddings.
8. **Transactional Outbox** (`backend/app/services/outbox_service.py`, `workers/outbox_worker.py`):
   - Business mutations (`event.ingest`, `event.review`) and `outbox_events` rows commit atomically in the same DB transaction.
   - Exponential backoff retries (`base_backoff * 2^(attempts-1)`), dead-lettering at `max_attempts`, and consumer idempotency-key deduplication.
9. **Backup & Recovery** ([backup_and_recovery.md](operations/backup_and_recovery.md), `scripts/backup_postgres.sh`, `scripts/restore_postgres.sh`):
   - Documented PostgreSQL `pg_dump` / `pg_restore` scripts with SHA-256 verification and retention pruning.
