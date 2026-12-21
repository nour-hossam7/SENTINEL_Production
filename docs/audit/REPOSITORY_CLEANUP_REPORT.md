# SENTINEL Production — Repository Cleanup & Finalization Report

- **Date:** 21 December 2026
- **Active Branch:** `feature/person-3-backend-security`
- **Base `main` Commit:** `06b982f` (untouched)
- **Prior P3 Commit:** `8f2382d`

---

## 1. Scope of Inspection

Inspected the entire repository across root scripts, `citic_core.py`, `live_bridge.py`, `site_security.py`, `app.py`, `video_processing/`, `multi_camera_intelligence/`, `backend/`, `configs/`, `scripts/`, `tools/`, `tests/`, `docs/`, `.gitignore`, `.env.example`, and dependency manifests.

### File Classification Summary

| Category | Paths | Decision |
|---|---|---|
| Production/runtime code (P1/P2) | `citic_core.py`, `live_bridge.py`, `site_security.py`, `app.py`, `video_processing/`, `multi_camera_intelligence/` | **Retained untouched** (zero regressions) |
| Production/runtime code (P3) | `backend/app/`, `backend/alembic.ini` | **Retained & hardened** (6 Technical Plan gaps closed) |
| Compatibility root wrappers | `cleanup_runs.py`, `validate_setup.py`, `START_WINDOWS.bat`, `START_LIVE_WINDOWS.bat` | **Retained** (documented CLI & Windows compatibility entry points) |
| Automated tests | `tests/` (14 modules), `backend/tests/` (8 modules) | **Retained & expanded** (`test_person4_handover_contracts.py` added; 2 unused imports removed) |
| Configuration & dependencies | `configs/`, `requirements.txt`, `requirements-backend.txt`, `requirements-test.txt`, `.env.example`, `.gitignore`, `pytest.ini` | **Cleaned & separated** (production vs. test deps; DB dumps added to `.gitignore`) |
| Operations & dev scripts | `scripts/{validate_setup,cleanup_runs}.py`, `scripts/{backup,restore}_postgres.sh`, `tools/` (16 diagnostic/evaluation/benchmark scripts) | **Retained** (all referenced by docs or manual validation workflows; none proven dead) |
| Documentation | `README.md`, `docs/` | **Organized & unified** (`docs/README.md` index, `docs/handover/`, `docs/audit/`, `docs/RELEASE_READINESS.md`) |
| Local-only / ignored assets | `.venv/`, `outputs/`, `runs/`, `models/`, `data/CITIC/capture*/`, `.env`, `*.dump`, `*.sqlite3` | **Kept outside Git** via `.gitignore` |

---

## 2. Issues Identified & Fixed

1. **Missing Official `Exporter` Role & Audited Event Export Endpoint (`backend/app/core/permissions.py`, `backend/app/api/v1/endpoints/events.py`):**
   - The Technical Plan specifies `Operator`, `Reviewer`, `Exporter`, and `Administrator` roles. Preserved existing `Admin`, `Operator`, `Reviewer`, and `Viewer` roles for backward compatibility and added the official **`Exporter`** role with `events:export` and `evidence:export` permissions plus an audited `GET /api/v1/events/export` endpoint (strictly excluding appearance features).
2. **Production Mock Adapter Safety Guard (`backend/app/core/config.py`):**
   - Previously `SENTINEL_VMS_ADAPTER=mock` could load even when `SENTINEL_ENV=production`. Added a Pydantic model validator explicitly rejecting `vms_adapter="mock"` in `production`.
3. **Technical Plan `CameraHealth` & Event Envelope Alignment (`backend/app/schemas/cameras.py`, `camera_service.py`, `schemas/surveillance.py`, `repositories/surveillance.py`, `endpoints/events.py`):**
   - Added top-level `state`, `last_frame_at`, `updated_at`, `gap_intervals`, and `tracker_epoch` to `CameraHealthRead` while retaining all existing fields.
   - Added `schema_version: "1.0"` to `EventRead` and `site_id`, `created_after`, `created_before` bounded time-range filtering to `GET /api/v1/events`.
4. **Time-Based Evidence Expiration Enforcement (`backend/app/services/evidence_service.py`):**
   - Added automatic ISO-8601 UTC `expires_at <= now` check in `to_safe_response()` so expired evidence always resolves to `status="expired"`, `available=False`, `playback_reference=None`.
5. **Outbox Failed-Message Visibility & Auditable Replay (`backend/app/api/v1/endpoints/outbox.py`, `repositories/reliability.py`, `api/v1/router.py`):**
   - Added `GET /api/v1/outbox` (`system:manage`) for inspecting `failed` / `dead_letter` messages and `POST /api/v1/outbox/{outbox_id}/replay` for auditable safe replay (`outbox.replay` recorded in `audit_logs`).
6. **Safe Local Dev Bootstrap CLI (`backend/app/db/bootstrap_dev.py`):**
   - Added a clean CLI to seed all 5 RBAC roles and optionally bootstrap a local dev Admin via environment variables (refuses to run in `production`, never hardcodes credentials).
7. **Dependency Separation & `.gitignore` Hardening (`requirements-backend.txt`, `requirements-test.txt`, `.gitignore`):**
   - Removed dev/test packages (`pytest`, `httpx`) from production `requirements-backend.txt` into dedicated `requirements-test.txt`.
   - Added `*.dump`, `*.dump.sha256`, `*.sqlite3`, `*.db`, `backups/`, and `live_output/` to `.gitignore`.
8. **Hygiene Cleanups:**
   - Removed 2 unused imports in `backend/tests/test_auth_and_mfa.py` and `backend/tests/test_database_and_migrations.py`.
   - Replaced a machine-specific absolute path in `docs/PERSON_3_FINAL_VERIFICATION_AUDIT.md` with `<repo-root>`.
   - Verified `0` broken local Markdown links across all documentation files.

---

## 3. Files Removed vs. Retained

- **Files removed:** **0 files deleted.** Every inspected root wrapper (`cleanup_runs.py`, `validate_setup.py`), tool script under `tools/`, and historical doc (`validation.md`, `validation_v1.md`, `SENTINEL_COMPLETE_PROJECT_GUIDE.md`) is referenced by existing docs, tests, or backward-compatible CLI workflows. Historical docs are clearly labeled in `docs/README.md` rather than destructively deleted.

---

## 4. Compatibility & Readiness Summary

- **Person 1 & Person 2 Compatibility:** 100% preserved — **0** Person 1 or Person 2 runtime or test files modified; all **139** non-external-media P1/P2 tests pass cleanly.
- **Person 3 Finalization:** All **29/29** backend tests pass (`46` OpenAPI paths, `54` operations, `15` ORM tables, `0` embedding columns, Alembic SQLite roundtrip + PostgreSQL offline DDL verified).
- **Person 4 Handover Readiness:** Ready for immediate Person 4 frontend/RAG integration via `docs/handover/PERSON_4_BACKEND_HANDOVER.md`, protected by `backend/tests/test_person4_handover_contracts.py`. **Zero Person 4 features were implemented.**
- **Deferred External Validations:** Live PostgreSQL server & backup/restore drills, live external OIDC IdP, real vendor VMS/NVR/ONVIF hardware, physical cameras/RTSP, and locally staged YOLO11n/CITIC real-media tests remain deferred pending external infrastructure.
