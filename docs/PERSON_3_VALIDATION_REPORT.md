# Person 3 — Backend, Database, VMS & Security Validation Report

- **Date:** 21 December 2026
- **Branch:** `feature/person-3-backend-security`
- **Environment:** Linux x86_64, Python `3.12.16`, FastAPI `0.168.4`, SQLAlchemy `2.1.10`, Alembic `1.20.1`, Pydantic `2.14.4`, PyJWT `2.15.1`, argon2-cffi `25.1.0`, pyotp `2.12.5`, psycopg `3.3.10`, HTTPX `0.29.0`, pytest `9.2.0` (isolated SQLite test DBs with `PRAGMA foreign_keys=ON` and full Alembic execution; no live PostgreSQL server or vendor VMS/IdP available locally).

---

## 1. Automated Verification Summary

| Check | Exact Command | Result |
|---|---|---|
| Full repository test suite (P1 + P2 + P3) | `.venv/bin/python -m pytest -v -p no:cacheprovider` | **162 passed, 3 skipped, 0 failed** (`64.51s`) |
| Person 3 backend suite only | `.venv/bin/python -m pytest -v -p no:cacheprovider backend/tests` | **23 passed, 0 skipped, 0 failed** |
| Existing Person 1 & 2 suite regression check | Included in full suite (`tests/`) | **139 passed, 3 skipped, 0 failed** (0 existing tests modified) |
| Alembic SQLite upgrade/downgrade/upgrade roundtrip | Executed in `test_alembic_upgrade_downgrade_roundtrip_and_schema_tables` | **Passed** (15 domain tables + `alembic_version`) |
| Alembic PostgreSQL offline SQL DDL generation | `.venv/bin/alembic -c backend/alembic.ini upgrade head --sql` | **Passed** (`16` `CREATE TABLE` statements generated cleanly, zero warnings) |
| Dependency consistency | `.venv/bin/python -m pip check` | **Passed** (`No broken requirements found.`) |
| Outbox worker CLI check | `.venv/bin/python -m backend.app.workers.outbox_worker --help` | **Passed** |
| Backup/restore script syntax check | `bash -n scripts/backup_postgres.sh && bash -n scripts/restore_postgres.sh` | **Passed** |

### Skipped Tests Explanation
All **3 skipped tests** belong to the existing Person 1 real-media tests requiring gitignored local assets (`models/yolo11n.pt` and `data/CITIC/capture1/*.mp4`):
1. `tests/test_bundled_real_media.py::test_three_real_capture1_videos_present`
2. `tests/test_real_yolo_bytetrack_integration.py::test_real_yolo11n_and_bytetrack_detect_and_persist_id_on_citic_video`
3. `tests/test_real_yolo_bytetrack_integration.py::test_real_multi_camera_live_bridge_with_real_yolo_and_previews`

Zero Person 3 tests were skipped or weakened.

---

## 2. Test Coverage Breakdown (`backend/tests/`)

| Test Module | Scenarios Verified |
|---|---|
| `test_auth_and_mfa.py` (8 tests) | Argon2id hashing (never plaintext), registration (`Viewer`-only + 409 duplicates), invalid credentials + lockout, expired/tampered/wrong-type JWT rejection, refresh token rotation + replay family revocation + logout revocation, password change & reset token single-use, full TOTP MFA enrollment/enable/login/recovery-code/disable + zero secret leakage, OIDC SSO unconfigured reporting & PKCE `S256` URL/claims mapping. |
| `test_rbac.py` (2 tests) | Unauthenticated deny-by-default (`401`) across all protected endpoints; full 4-role matrix (`Admin`, `Operator`, `Reviewer`, `Viewer`); privilege-escalation rejection (`403`) for non-admin role creation/assignment; custom role creation & assignment by `Admin`. |
| `test_database_and_migrations.py` (3 tests) | Alembic `upgrade head -> downgrade base -> upgrade head`, PostgreSQL offline DDL verification (`--sql`), privacy check verifying no `appearance_feature` column exists, uniqueness/FK/check constraints, and transaction rollback atomicity. |
| `test_events_and_p1_p2_integration.py` (4 tests) | `TrackingObservation` validation via Person 2 contract, `appearance_feature` stripping, `(camera_id, tracker_epoch, local_track_id)` scope isolation & collision rejection, deterministic `evt-<rule_id>-<16hex>` idempotent event ingestion & duplicate replay, `identity_verified=False` enforcement on automated ingest, Person 2 `normalize_review_state` + human review transition, and live `bridge_status.json` (`assess_health_freshness`, `clock_sync_verified=False`) + legacy `events.sqlite3` import. |
| `test_vms_and_evidence.py` (2 tests) | `MockVMSAdapter` connect/disconnect/failure injection/cameras/streams/recordings/unavailable playback, `UnconfiguredVMSAdapter` honest 503 fallback, available vs. unavailable evidence (never fabricates URLs), RBAC enforcement (`Viewer` 403 / `Reviewer` 200), path traversal & raw OS path rejection (`422`), zero internal host path exposure. |
| `test_audit_and_outbox.py` (2 tests) | Append-only `AuditLog` ORM immutability (`AuditLogImmutabilityError` on update/delete + HTTP 405 on DELETE), secret/RTSP/embedding redaction, transactional outbox delivery, exponential backoff timing, dead-letter transition after `max_attempts`, idempotent duplicate-delivery prevention, and `OutboxWorker` execution. |
| `test_api_smoke.py` (2 tests) | `/health`, `/ready`, `/api/v1/health`, `/api/v1/ready`, `/api/v1/openapi.json` route registration, `X-Request-ID` header propagation, pagination, and full end-to-end API + worker lifecycle. |

---

## 3. Deferred External Infrastructure Validation

The following validations cannot be claimed as verified without external infrastructure:
- Live PostgreSQL server migration, concurrency/locking, and `pg_dump`/`pg_restore` execution.
- Real vendor VMS/NVR/ONVIF device integration and stream retrieval.
- Live external OIDC Identity Provider (JWKS signature validation, token exchange, and login callback).
- Production TLS termination, reverse proxy rate limiting, secrets management, and multi-worker load testing.
