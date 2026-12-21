# SENTINEL Production — Person 3 Final Report

- **Date:** 21 December 2026
- **Subsystem:** Person 3 — Backend, Database, VMS Integration & Security
- **Active Branch:** `feature/person-3-backend-security`

---

## A. Executive Summary

Person 3 has been implemented as a modular FastAPI monolith (`backend/`) on top of the verified Person 1 (Computer Vision & Video Processing) and Person 2 (Multi-Camera Tracking & Event Intelligence) baseline without altering or breaking any Person 1 or Person 2 implementation.

Key outcomes:
- Built the complete REST API v1 (`/api/v1/*`), SQLAlchemy 2.x normalized schema (15 domain tables), and Alembic initial migration (`0001_initial_sentinel_backend`).
- Implemented Argon2id password hashing, JWT short-lived access tokens, rotating refresh tokens with reuse-family revocation, login failure lockout, password change/reset, Fernet-encrypted RFC 6238 TOTP MFA with recovery codes, provider-independent OIDC PKCE (`S256`) SSO adapter, and deny-by-default 4-role server-side RBAC (`Admin`, `Operator`, `Reviewer`, `Viewer`).
- Integrated Person 1 and Person 2 contracts (`TrackingObservation`, `ObservationSegment`, `RuleEvent`, `EvidenceRef`, `CameraHealth`, `bridge_status.json`, and read-only `events.sqlite3`) with idempotent deterministic event ingestion (`evt-<rule_id>-<16hex>`), zero appearance-feature persistence, preserved `(camera_id, tracker_epoch, local_track_id)` scope, and human-in-the-loop review normalization.
- Implemented provider-independent VMS abstraction + `MockVMSAdapter`, path-validated secure evidence metadata management (never fabricating playback URLs), ORM-enforced append-only audit logging with sensitive-data redaction, transactional outbox delivery with exponential backoff/dead-lettering, and PostgreSQL backup/restore scripts.
- Verified with **162 passed, 3 skipped, 0 failed** across the entire repository (`139` existing P1/P2 tests + `23` new Person 3 tests), clean compilation of `120` Python files, Alembic upgrade/downgrade roundtrip + offline PostgreSQL DDL generation (`16` tables), and clean `pip check`.
- External infrastructure integrations (live PostgreSQL server & restore drills, live external OIDC Identity Provider, real vendor VMS/NVR/ONVIF hardware, and real cameras) remain explicitly documented as **deferred**.

---

## B. Repository and Branch Information

| Property | Value |
|---|---|
| Active branch | `feature/person-3-backend-security` |
| `main` branch status | **Unmodified** (`06b982f`, untouched) |
| Starting commit (branch base) | `06b982f` (`Add final Person 1 & Person 2 Git audit report and Person 3 handoff`) |
| Implementation commit | `75b41a3154cc9ae0bb8be6beed27ac22a0ff178c` (`75b41a3`) |
| Final report commit | Committed immediately after `75b41a3` on `feature/person-3-backend-security` |
| Push status | **Not pushed** (strictly local per repository protection rules) |
| Modified existing files (4) | `README.md`, `pytest.ini`, `docs/api/api_contract.md`, `docs/architecture/system_architecture.md` |
| Added Person 3 files (85 total incl. this report) | `.env.example`, `requirements-backend.txt`, `backend/` (64 app/migration/config files + 9 test files), `scripts/backup_postgres.sh`, `scripts/restore_postgres.sh`, and 8 documentation files under `docs/` |
| Person 1 / Person 2 source files modified | **0** (`citic_core.py`, `live_bridge.py`, `video_processing/`, `multi_camera_intelligence/`, `site_security.py`, `app.py`, `tests/` all untouched) |

---

## C. Architecture

Modular monolith under `backend/app/` strictly separated from Person 1 real-time video capture threads (see [backend_architecture.md](architecture/backend_architecture.md)):

- `backend/app/main.py`: FastAPI app factory (`create_app`), lifespan VMS hook, CORS, `CorrelationIdMiddleware`, centralized error handlers, OpenAPI `/api/v1/docs`, `/health`, and `/ready`.
- `backend/app/core/`: Environment `Settings` (`config.py`), Argon2id/JWT/Fernet/TOTP primitives (`security.py`), deny-by-default RBAC (`permissions.py`), domain exceptions (`exceptions.py`), and JSON structured logging + redactor (`logging.py`).
- `backend/app/middleware/`: `CorrelationIdMiddleware` propagating `X-Request-ID`.
- `backend/app/db/`: SQLAlchemy 2.x `Base`, PostgreSQL connection-pooled `DatabaseManager`, idempotent RBAC `seed_rbac_defaults()`, and Alembic migrations (`backend/alembic.ini`, `migrations/`).
- `backend/app/models/`, `schemas/`, `repositories/`: Normalized ORM models, strict Pydantic v2 DTOs (never exposing ORM internals or secrets), and `selectinload`-optimized repositories.
- `backend/app/services/`: `AuthService`, `OIDCProviderAdapter`, `CameraService`, `IngestionService`, `ReviewService`, `EvidenceService`, `AuditService`, `OutboxProcessor`.
- `backend/app/integrations/vms/`: `VMSAdapter` ABC, `MockVMSAdapter`, `UnconfiguredVMSAdapter`, and `create_vms_adapter()`.
- `backend/app/workers/outbox_worker.py`: Isolated transactional outbox worker CLI (`python -m backend.app.workers.outbox_worker`).

---

## D. Database

Normalized PostgreSQL-first SQLAlchemy 2.x schema managed via Alembic revision `0001_initial_sentinel_backend` (see [schema.md](database/schema.md)):

- **Identity & Access (7 tables):** `users`, `roles`, `permissions`, `user_roles`, `role_permissions`, `refresh_token_sessions`, `password_reset_tokens`.
- **Surveillance & Intelligence (6 tables):** `cameras`, `track_segments`, `tracking_observations`, `events`, `evidence`, `review_records`.
- **Reliability & Compliance (2 tables):** `audit_logs`, `outbox_events`.
- **Constraints & Indexes:** Explicit PKs, FKs (`CASCADE`, `RESTRICT`, `SET NULL`), unique constraints (`username`, `email`, `camera_id`, `segment_id`, `event_id`, `evidence_id`, `idempotency_key`, observation 5-tuple), check constraints (`review_state`, `quality_state`, `event_status`, `evidence.status`, `outbox.status`), and composite query indexes (`(camera_id, tracker_epoch, local_track_id)`, `(camera_id, event_type, created_at)`, `(status, next_attempt_at)`, `(action, created_at)`).
- **Privacy Verification:** Zero `appearance_feature`, `feature`, or `embedding` columns exist in the schema.

---

## E. Authentication and Security

Full details in [authentication_and_authorization.md](security/authentication_and_authorization.md):

- **Passwords:** Argon2id (`argon2-cffi`), strength policy (>=10 chars, upper/lower/digit), lockout after `SENTINEL_MAX_LOGIN_FAILURES`, password change revoking active sessions, and single-use SHA-256 hashed password reset tokens.
- **JWT & Refresh Rotation:** Env-loaded `SENTINEL_JWT_SECRET_KEY` (hard-fails on weak/placeholder keys in `staging`/`production`), short-lived access tokens (`type="access"`), rotating refresh tokens (`type="refresh"`) tracked by `token_jti`, `token_hash`, and `token_family_id`. Replay of a previously rotated refresh token immediately revokes the entire token family and writes an `auth.refresh_reuse_detected` audit log.
- **TOTP MFA:** Fernet-encrypted Base32 secret at rest, `otpauth://` provisioning URI returned once at enrollment, 6-digit TOTP verification on enable/login/verify/disable, and 8 single-use SHA-256 hashed recovery codes. Secrets are never exposed in `/auth/me`, `/users`, or logs.
- **OIDC SSO Architecture:** Provider-independent `OIDCProviderAdapter` with Authorization Code + PKCE (`S256`) URL generation and verified claims mapping. Honestly reports `deferred_unconfigured` and returns HTTP `503` when external IdP configuration is absent.
- **RBAC:** Server-side deny-by-default enforcement across `Admin` (all 17 permissions), `Operator` (camera/track/event/observation ingestion & VMS read), `Reviewer` (event review & authorized evidence read), and `Viewer` (read-only cameras/tracks/events). Self-registration assigns `Viewer` only; privilege escalation attempts return `403`.

---

## F. API

All versioned endpoints live under `/api/v1` (OpenAPI at `/api/v1/openapi.json`):

| Group | Endpoints | Auth / Permission Required |
|---|---|---|
| Health | `GET /health`, `GET /ready`, `GET /api/v1/health`, `GET /api/v1/ready` | Public (orchestrator probes) |
| Authentication | `POST /auth/register`, `POST /auth/login`, `POST /auth/refresh`, `POST /auth/password-reset/request`, `POST /auth/password-reset/confirm`, `GET /auth/sso/status`, `GET /auth/sso/authorize` | Public |
| Account & MFA | `POST /auth/logout`, `GET /auth/me`, `POST /auth/change-password`, `POST /auth/mfa/enroll`, `POST /auth/mfa/enable`, `POST /auth/mfa/verify`, `POST /auth/mfa/disable` | Authenticated Bearer JWT |
| Users | `GET /users`, `GET /users/{id}` | `users:read` |
| Users (Admin write) | `POST /users`, `PATCH /users/{id}`, `DELETE /users/{id}` | `users:write` |
| Role Assignment | `PUT /users/{id}/roles` | `roles:write` |
| Roles & Permissions | `GET /roles`, `GET /permissions` / `POST /roles`, `PATCH /roles/{id}` | `roles:read` / `roles:write` |
| Cameras & Health | `GET /cameras`, `GET /cameras/{id}`, `GET /cameras/{id}/health` / `POST /cameras`, `PATCH /cameras/{id}` | `cameras:read` / `cameras:write` |
| VMS | `GET /vms/health`, `GET /vms/cameras` | `vms:read` |
| Observations | `GET /observations` / `POST /observations` / `POST /observations/sync-bridge` | `observations:read` / `observations:write` / `observations:write + events:write` |
| Tracks | `GET /tracks`, `GET /tracks/{id}` | `tracks:read` |
| Events | `GET /events`, `GET /events/{id}`, `GET /events/{id}/timeline` / `POST /events` | `events:read` / `events:write` |
| Reviews | `POST /events/{id}/review` / `GET /reviews`, `GET /reviews/{id}` | `events:review` / `events:read` |
| Evidence | `GET /events/{id}/evidence`, `GET /evidence/{id}` / `POST /evidence/metadata` | `evidence:read` / `evidence:write` |
| Audit Logs | `GET /audit-logs` | `audit:read` (append-only; no write/delete routes) |

---

## G. P1/P2 Integration

- **Zero modification to Person 1 / Person 2 code:** All integration is implemented via service adapters importing existing contract helpers (`validate_observation_contract`, `make_idempotent_event_id`, `make_evidence_id`, `normalize_review_state`, `update_review_state`, `VALID_QUALITY_STATES`, `VALID_EVENT_STATUSES`, `VALID_EVIDENCE_STATUSES`, and `video_processing.capture.assess_health_freshness`).
- **Track scope & privacy:** Preserves `(camera_id, tracker_epoch, local_track_id)` and `track_segment_id`, rejects scope collisions, never merges local track IDs across cameras, and strips `appearance_feature` before persistence.
- **Event idempotency & human-in-the-loop:** Enforces `evt-<rule_id>-<16hex>` uniqueness (first ingest returns `201` with `created=True`; duplicate replay returns `200` with `idempotent_replay=True`, zero duplicate rows/outbox records). Automated ingestion always stores `identity_verified=False`.
- **Non-blocking bridge sync:** `CameraService.get_camera_health()` and `IngestionService.sync_from_bridge_artifacts()` read `bridge_status.json` (assessing snapshot freshness via `assess_health_freshness()`, preserving `clock_sync_verified=False`) and read-only `events.sqlite3` (`event_log`) completely outside capture threads.

---

## H. VMS Integration

See [vms_integration.md](integrations/vms_integration.md):
- Implemented provider-independent `VMSAdapter` ABC, `MockVMSAdapter` (with connect/disconnect/camera/stream/recording/playback/failure simulation), and `create_vms_adapter()` config factory.
- Selecting any non-mock adapter (`onvif`, etc.) returns `UnconfiguredVMSAdapter`, which honestly reports `status="unconfigured"` and raises `VMSNotConfiguredError` (HTTP `503`). No real vendor VMS/NVR integration is claimed.

---

## I. Evidence and Audit

- **Evidence (`EvidenceService`):** Enforces `evidence:read` / `evidence:write` RBAC, validates relative storage keys strictly inside `SENTINEL_EVIDENCE_STORAGE_ROOT` (rejecting `..`, absolute OS paths, Windows drive letters, null bytes, and raw URLs with HTTP `422`), never leaks host filesystem paths, and explicitly returns `available=False`, `status="unavailable"`, `playback_reference=None` whenever `status == "unavailable"` or the backing file is absent.
- **Audit (`AuditService` + `AuditLog`):** Records login success/failure, logout, refresh-reuse detection, password changes/resets, MFA lifecycle, user/role/camera mutations, event ingestion, event reviews, and evidence access with actor, correlation ID, and result. ORM `before_update`/`before_delete` listeners raise `AuditLogImmutabilityError`; `sanitize_value()` strips passwords, JWT secrets, refresh tokens, RTSP credentials, and `appearance_feature`.

---

## J. Transactional Outbox

- Domain writes (`event.ingest`, `event.review`) and `OutboxEvent` creation commit atomically in the same SQLAlchemy transaction.
- `OutboxProcessor` delivers due events in bounded batches, retries transient failures with exponential backoff (`base_backoff * 2^(attempts-1)`), transitions exhausted rows (`attempts >= max_attempts`) to `dead_letter` with structured error logging, and guards against duplicate downstream execution via `idempotency_key`.
- Isolated execution via `backend/app/workers/outbox_worker.py` (`python -m backend.app.workers.outbox_worker [--once]`).

---

## K. Testing Results

| Check | Exact Command | Passed | Failed | Skipped | Notes |
|---|---|---:|---:|---:|---|
| Full suite (P1 + P2 + P3) | `.venv/bin/python -m pytest -v -p no:cacheprovider` | **162** | **0** | **3** | 139 P1/P2 + 23 P3 tests passed in `64.51s`; 0 warnings |
| Person 3 backend suite | `.venv/bin/python -m pytest -v -p no:cacheprovider backend/tests` | **23** | **0** | **0** | Auth, MFA, SSO, RBAC, DB/migrations, P1/P2 integration, VMS, Evidence, Audit, Outbox, API smoke |
| Python compilation | `py_compile` across all project `.py` files | **120** | **0** | **0** | All 120 Python files compiled cleanly |
| Dependency check | `.venv/bin/python -m pip check` | **Pass** | **0** | **0** | `No broken requirements found.` |
| Alembic SQLite roundtrip | `test_alembic_upgrade_downgrade_roundtrip_and_schema_tables` | **Pass** | **0** | **0** | `upgrade head -> downgrade base -> upgrade head` |
| Alembic PostgreSQL DDL | `.venv/bin/alembic -c backend/alembic.ini upgrade head --sql` | **Pass** | **0** | **0** | `16` `CREATE TABLE` statements generated cleanly |
| Outbox worker CLI | `.venv/bin/python -m backend.app.workers.outbox_worker --help` | **Pass** | **0** | **0** | Exited `0` |
| Backup/restore scripts | `bash -n scripts/backup_postgres.sh && bash -n scripts/restore_postgres.sh` | **Pass** | **0** | **0** | Syntax verified; live PG restore deferred |
| Patch & secret hygiene | `git diff --check` + regex scan | **Pass** | **0** | **0** | Zero whitespace issues; zero real secrets |

**Reason for the 3 skipped tests:** All 3 are existing Person 1 tests (`tests/test_bundled_real_media.py::test_three_real_capture1_videos_present`, `tests/test_real_yolo_bytetrack_integration.py::test_real_yolo11n_and_bytetrack_detect_and_persist_id_on_citic_video`, and `test_real_multi_camera_live_bridge_with_real_yolo_and_previews`) that require gitignored local `models/yolo11n.pt` and `data/CITIC/capture1/*.mp4`.

---

## L. Limitations and Deferred Work

- **Real PostgreSQL infrastructure:** Live PostgreSQL server migration execution, concurrent load/locking behavior, and actual `pg_dump`/`pg_restore` disaster-recovery drills were not executed because no PostgreSQL server is installed in this environment (SQLite with FK enforcement + offline PostgreSQL DDL generation were verified instead).
- **Real VMS / NVR hardware:** No ONVIF or vendor VMS (Milestone, Genetec, etc.) hardware or SDK is connected; only the abstract interface and `MockVMSAdapter` were tested.
- **Real cameras & RTSP streams:** Inherited deferred real-world validation from Person 1 (no physical cameras or RTSP streams available here).
- **Production Identity Provider (OIDC SSO):** Live JWKS signature verification and IdP token exchange require external IdP credentials and tenant configuration.
- **Production secrets & deployment hardening:** Production deployment requires external secret injection (`SENTINEL_JWT_SECRET_KEY`, `SENTINEL_MFA_ENCRYPTION_KEY`, DB credentials), TLS reverse proxy, rate limiting, and dedicated message-broker delivery handler plugged into `OutboxProcessor`.

---

## M. Readiness Assessment

| Component / Capability | Status |
|---|---|
| Modular FastAPI Backend Architecture & API v1 | **IMPLEMENTED AND TESTED** |
| Normalized Relational Schema & Alembic Migrations (SQLite roundtrip + PG offline DDL) | **IMPLEMENTED AND TESTED** |
| Live PostgreSQL Server Execution & Concurrency Verification | **DEFERRED — EXTERNAL INFRASTRUCTURE REQUIRED** |
| Argon2id Password Auth, Lockout, Change & Reset Architecture | **IMPLEMENTED AND TESTED** |
| JWT Access Tokens, Refresh Rotation, Replay Revocation & Logout | **IMPLEMENTED AND TESTED** |
| TOTP MFA Enrollment, Verification, Recovery Codes & Disable | **IMPLEMENTED AND TESTED** |
| Server-Side RBAC (`Admin`, `Operator`, `Reviewer`, `Viewer`) | **IMPLEMENTED AND TESTED** |
| OIDC SSO Adapter Architecture (PKCE `S256` & Claims Mapper) | **IMPLEMENTED BUT NOT FULLY VERIFIED** |
| Live External OIDC Identity Provider Integration | **DEFERRED — EXTERNAL INFRASTRUCTURE REQUIRED** |
| Person 1 & Person 2 Contract Integration (`TrackingObservation`, `RuleEvent`, `bridge_status.json`, `events.sqlite3`) | **IMPLEMENTED AND TESTED** |
| VMS Abstraction Interface & `MockVMSAdapter` | **MOCKED / SIMULATED** |
| Real Vendor VMS / NVR / ONVIF Integration | **DEFERRED — EXTERNAL INFRASTRUCTURE REQUIRED** |
| Secure Evidence Metadata Management & Path-Traversal Prevention | **IMPLEMENTED AND TESTED** |
| Append-Only Audit Logging & Sensitive-Data Redaction | **IMPLEMENTED AND TESTED** |
| Transactional Outbox & Isolated `OutboxWorker` (Retries, Backoff, Dead-Letter, Idempotency) | **IMPLEMENTED AND TESTED** |
| PostgreSQL Backup & Restore Scripts (`scripts/backup_postgres.sh`, `scripts/restore_postgres.sh`) | **IMPLEMENTED BUT NOT FULLY VERIFIED** |
| Real PostgreSQL Restore Drill & Off-Host Encrypted Backup Verification | **DEFERRED — EXTERNAL INFRASTRUCTURE REQUIRED** |

---

## N. Final Recommendation

**Ready for handoff to Person 4 (Frontend, RAG & LLM Assistant) on the software/API layer**, with clear infrastructure prerequisites before production deployment:

1. **Person 4 can integrate immediately** against `/api/v1/*` OpenAPI schemas (`/api/v1/openapi.json`), Bearer JWT auth + refresh rotation, TOTP MFA endpoints, server-side RBAC roles, paginated cameras/observations/tracks/events/timeline/reviews/evidence/audit endpoints, and `X-Request-ID` correlation headers.
2. **Pre-production blockers to resolve once external infrastructure is provisioned:**
   - Provision PostgreSQL and execute `alembic -c backend/alembic.ini upgrade head` plus a verified `backup_postgres.sh` / `restore_postgres.sh` drill.
   - Configure a real OIDC IdP if SSO login is required.
   - Implement and validate a vendor `VMSAdapter` against an authorized NVR/VMS if live VMS integration is required.
   - Connect a real downstream broker/webhook handler to `OutboxProcessor` if external event consumers are deployed.
   - Clear Ultralytics AGPL-3.0 / Enterprise and dataset licensing terms before commercial deployment.
