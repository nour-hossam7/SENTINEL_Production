# SENTINEL Production — Person 4 Backend Handover Guide

- **Audience:** Person 4 (Frontend, Dashboard, RAG & AI Assistant)
- **Backend API Version:** `/api/v1` (OpenAPI 3.1 at `/api/v1/openapi.json`, interactive Swagger UI at `/api/v1/docs`)
- **Scope Boundary:** Person 1, Person 2, and Person 3 are complete at the software/API layer. **Person 4 does NOT need to modify any Person 1 or Person 2 modules (`citic_core.py`, `live_bridge.py`, `video_processing/`, `multi_camera_intelligence/`)** to build the frontend, dashboard, or AI assistant.

---

## 1. Starting the Backend Locally

### Prerequisites
- Python **3.12** (verified; 3.11 compatible).
- Separate dependency manifests:
  - `requirements.txt` — Core CV / Person 1 & Person 2 runtime.
  - `requirements-backend.txt` — Person 3 FastAPI backend runtime.
  - `requirements-test.txt` — `pytest` and `httpx` for automated tests.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-backend.txt -r requirements-test.txt
```

*(Install `requirements.txt` and platform PyTorch as well if you also want to run Person 1/2 CV pipelines or the full repository pytest suite.)*

---

## 2. Environment Variables Configuration

Copy `.env.example` to `.env` (never commit `.env`):

```bash
cp .env.example .env
```

For quick local development without a PostgreSQL server, you can point `SENTINEL_DATABASE_URL` to a local SQLite file (PostgreSQL is the production target):

```env
SENTINEL_ENV=development
SENTINEL_DATABASE_URL=sqlite:///./live_output/sentinel_dev.sqlite3
SENTINEL_JWT_SECRET_KEY=replace-with-a-random-32-plus-char-local-dev-secret
SENTINEL_CORS_ORIGINS=http://localhost:3000,http://localhost:5173,http://localhost:8501
SENTINEL_VMS_ADAPTER=mock
SENTINEL_OIDC_ENABLED=false
SENTINEL_EVIDENCE_STORAGE_ROOT=live_output/evidence
SENTINEL_BRIDGE_STATUS_PATH=live_output/bridge_status.json
SENTINEL_BRIDGE_EVENTS_DB_PATH=live_output/events.sqlite3
```

> **Production Safety:** Setting `SENTINEL_ENV=production` rejects placeholder/weak `SENTINEL_JWT_SECRET_KEY` values **and** rejects `SENTINEL_VMS_ADAPTER=mock` so development mocks can never silently activate in production.

---

## 3. Running Database Migrations

```bash
# Apply Alembic schema migrations (PostgreSQL or local dev SQLite)
.venv/bin/alembic -c backend/alembic.ini upgrade head

# Optional: inspect PostgreSQL DDL without connecting to a live server
.venv/bin/alembic -c backend/alembic.ini upgrade head --sql
```

---

## 4. Creating a Local Development User Safely

Seed the 5 official RBAC roles (`Admin`, `Operator`, `Reviewer`, `Exporter`, `Viewer`) and optionally create an initial local dev Admin account via environment variables (no hardcoded passwords; disabled when `SENTINEL_ENV=production`):

```bash
SENTINEL_BOOTSTRAP_ADMIN_USERNAME=dev_admin \
SENTINEL_BOOTSTRAP_ADMIN_EMAIL=dev_admin@sentinel.example.com \
SENTINEL_BOOTSTRAP_ADMIN_PASSWORD='DevAdminPass123!' \
.venv/bin/python -m backend.app.db.bootstrap_dev
```

Alternatively, public self-registration (`POST /api/v1/auth/register`) creates a least-privilege **`Viewer`** account (an `Admin` can later assign `Operator`, `Reviewer`, or `Exporter` via `PUT /api/v1/users/{id}/roles`).

### Start the API Server (and Optional Outbox Worker)

```bash
.venv/bin/uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
# Separate terminal (optional outbox consumer):
.venv/bin/python -m backend.app.workers.outbox_worker
```

Verify liveness and readiness:
- `GET http://127.0.0.1:8000/api/v1/health` → `200 {"status": "ok", ...}`
- `GET http://127.0.0.1:8000/api/v1/ready` → `200 {"status": "ready", "database": "ok", ...}`

---

## 5. Authentication Flow (Login, Bearer Tokens, Refresh & Logout)

1. **Login:** `POST /api/v1/auth/login` with `{"username": "...", "password": "...", "totp_code": "..."}` (`totp_code` required only if `mfa_enabled: true`).
2. **Attach Access Token:** Send `Authorization: Bearer <access_token>` on all protected requests. Access tokens expire after `SENTINEL_ACCESS_TOKEN_EXPIRE_MINUTES` (default 15 minutes).
3. **Current User, Permissions & Site Scope:** Call `GET /api/v1/auth/me` after login to fetch `roles`, `permissions` (21 total across 5 roles), and `allowed_sites` (`null` = unrestricted; array of site IDs = site-scoped). Use these for UI capability gating — the backend enforces RBAC and site-scope authorization server-side on every request.
4. **Refresh Token Rotation:** When an access token expires (`401`, `error.code == "token_expired"`), call `POST /api/v1/auth/refresh` with `{"refresh_token": "<current_refresh_token>"}`. Store **both** the new `access_token` and the rotated `refresh_token`. **Never replay a previously rotated refresh token** — replay detection revokes the entire session family.
5. **Logout:** Call `POST /api/v1/auth/logout` with `{"refresh_token": "<refresh_token>", "revoke_all_sessions": false}` (or `true` to log out all devices).
6. **MFA Lifecycle:** `POST /api/v1/auth/mfa/enroll` → scan `provisioning_uri` QR → `POST /api/v1/auth/mfa/enable` (returns 8 one-time recovery codes shown once) → `POST /api/v1/auth/mfa/disable` (requires password + TOTP/recovery code).

### Frontend CORS & API Base URL Setup
- Configure your frontend base URL via environment variable (e.g., `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000/api/v1` or `VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1`).
- Ensure your frontend dev origin is listed in `SENTINEL_CORS_ORIGINS` (default includes `http://localhost:3000,http://localhost:5173,http://localhost:8501`).

---

## 6. Obtaining Cameras and Camera Health

- **List cameras:** `GET /api/v1/cameras?limit=50&offset=0` (requires `cameras:read`).
- **Camera health:** `GET /api/v1/cameras/{camera_id}/health` (requires `cameras:read`).
  - Returns Technical Plan `CameraHealth` fields: `camera_id`, `state`, `last_frame_at`, `updated_at`, `gap_intervals`, `clock_uncertainty_ms`, `tracker_epoch`, plus `bridge_snapshot_fresh`, `clock_sync_verified`, and `health`.
  - **UI rule:** If `clock_sync_verified` is `false`, display cross-camera timestamps with an explicit unverified-clock warning. If `bridge_snapshot_fresh` is `false`, show a stale-telemetry banner.
- **VMS status:** `GET /api/v1/vms/health` and `GET /api/v1/vms/cameras` (requires `vms:read`). Always display an explicit indicator when `is_mock: true`.

---

## 7. Retrieving Events, Track Segments, Cases & Opening Review Context

- **List events with filters & pagination:**
  `GET /api/v1/events?site_id=hq&camera_id=CAM_01&review_state=pending&created_after=2026-12-21T00:00:00Z&limit=50&offset=0` (requires `events:read`; automatically restricted to the user's `allowed_sites` when site-scoped).
  - Every event carries `schema_version`, `event_id` (`evt-<rule_id>-<16hex>`), `site_id`, `camera_id`, `zone_id`, `observed_interval`, `quality_state`, `review_state`, `coverage_gaps`, and `identity_verified` (always `false` until an authorized human reviewer explicitly confirms).
- **List track segments:**
  `GET /api/v1/tracks?camera_id=CAM_01&tracker_epoch=1&limit=50&offset=0` (requires `tracks:read`).
  - Track IDs are strictly scoped by `(camera_id, tracker_epoch, local_track_id)` and `segment_id`. Never present `local_track_id` or `provisional_global_id` as verified identity.
- **Cases & Case-Event Linking:**
  - `POST /api/v1/cases` (`cases:write`) — Create an investigation case (`status`: `open|in_review|closed|archived`, `priority`: `low|medium|high|critical`) scoped to a `site_id` with optional initial `event_ids`.
  - `GET /api/v1/cases?site_id=...&status=open&priority=high&limit=50&offset=0` (`cases:read`) — List permitted cases (automatically restricted to `allowed_sites`).
  - `GET /api/v1/cases/{case_id}` (`cases:read`) and `PATCH /api/v1/cases/{case_id}` (`cases:write`) — Inspect or update case status/priority/assignment.
  - `POST /api/v1/cases/{case_id}/events/{event_id}` (`cases:write`) — Link an event to a case (enforces same-site isolation and logs `case.link_event`).
- **Open full review context (Event Timeline):**
  `GET /api/v1/events/{event_id}/timeline` (requires `events:read` + site access).
  - Returns the `event`, linked `segment` (if persisted), chronological `reviews`, and `evidence` (populated automatically only when the authenticated user also holds `evidence:read`).

---

## 8. Submitting Human Review Decisions

- **Submit review:** `POST /api/v1/events/{event_id}/review` (requires `events:review` + site access — granted to `Reviewer` and `Admin`).
- **Allowed `review_state` values:** `"pending"`, `"confirmed"`, `"rejected"`, `"uncertain"` (human alias `"Pending Review"` also normalizes to `"pending"`).
- **Identity verification invariant:** Leave `identity_verified` unset (`null`) unless your UI provides an explicit, audited human identity-confirmation control. Never auto-set `identity_verified: true`.
- **Deterministic fallback requirement (Technical Plan):** The review workflow (`GET /events`, `GET /events/{id}/timeline`, `POST /events/{id}/review`, `GET /cases`, `GET /evidence/{id}`) operates completely independently of any Person 4 AI/RAG assistant and must remain usable if LLM services are offline.

---

## 9. Resolving Evidence & Handling Unavailable / Expired Evidence

- **List event evidence:** `GET /api/v1/events/{event_id}/evidence` (requires `evidence:read` + site access).
- **Resolve evidence record:** `GET /api/v1/evidence/{evidence_id}` (requires `evidence:read` + site access; re-checks authorization on every call and logs `evidence.access` in `audit_logs`).
- **Explicit availability states:**
  - `status == "available"` and `available == true` → `playback_reference` is an opaque API reference (`/api/v1/evidence/{evidence_id}`); raw OS filesystem paths are never exposed.
  - `status == "unavailable"` → `available == false`, `playback_reference == null`, `unavailability_reason` explains why (e.g. `no_recording_available` or `media_file_not_found_in_storage`). Show an honest "Recording unavailable" state; never render a broken video player.
  - `status == "pending"` → Clip export is still pending.
  - `status == "expired"` → Automatically enforced when `expires_at <= now` UTC; `playback_reference == null`.

---

## 10. Handling Authorization Failures, Pagination & OpenAPI

- **Standard Error Envelope:** All errors return:
  ```json
  {
    "error": {
      "code": "permission_denied",
      "message": "Insufficient permissions to perform this action",
      "correlation_id": "a1b2c3d4...",
      "details": {"missing_permissions": ["events:review"]}
    }
  }
  ```
- **HTTP Status Conventions:**
  - `401` (`missing_token`, `token_expired`, `invalid_token`, `account_locked`, `mfa_required`) → refresh token or redirect to login/MFA prompt.
  - `403` (`permission_denied`, `site_access_denied`) → display role- or site-restricted notice; do not retry.
  - `404` (`not_found`) → resource does not exist.
  - `409` (`conflict`) → duplicate username/email/camera/evidence ID.
  - `422` (`request_validation_error` / `validation_error`) → surface field-level validation feedback.
  - `503` (`service_unavailable` / `vms_unavailable`) → external integration unconfigured or disconnected.
- **Correlation IDs:** Every response returns `X-Request-ID`; optionally send your own `X-Request-ID` header from the frontend to correlate UI actions with backend logs and `audit_logs`.
- **Pagination:** All list endpoints accept `limit` (`1..200`, default `50`) and `offset` (`>=0`, default `0`) and return `{"items": [...], "total": N, "limit": L, "offset": O}`.
- **OpenAPI Docs:** Browse live schemas (`49` paths / `59` operations) at `http://127.0.0.1:8000/api/v1/docs` or generate TypeScript clients from `http://127.0.0.1:8000/api/v1/openapi.json`.

---

## 11. Future Person 4 AI / RAG Assistant Boundary (Read-Only Governance)

When Person 4 builds the RAG pipeline and local LLM assistant:
- **Read-only access only:** The assistant MUST NOT mutate cases, submit review decisions, modify cameras/users/roles, or trigger exports.
- **Permission & site isolation:** Always pass the authenticated user's Bearer token when retrieving events/cases so `allowed_sites` and RBAC are enforced server-side. Never cache or retrieve unauthorized cases across users.
- **No raw footage or appearance embeddings:** The assistant MUST NOT ingest raw video frames, still images, `appearance_feature` vectors, credentials, or internal filesystem paths.
- **Grounded citations:** Cite only approved SOP document versions and authorized, reviewed event/case records (with explicit `event_id` / `case_id` / SOP source version references). Support both English and Arabic SOP/query evaluation.
- **Zero coupling to deterministic review:** If the LLM or vector store fails, the deterministic dashboard review workflow MUST continue working unaffected.

---

## 12. Recommended Integration Order & First Files for Person 4

### Recommended Build Sequence
1. Auth client (`POST /auth/login`, `POST /auth/refresh`, `POST /auth/logout`, `GET /auth/me`, MFA modals) + `X-Request-ID` interceptor.
2. Live operational overview (`GET /health`, `GET /ready`, `GET /cameras`, `GET /cameras/{id}/health`, `GET /vms/health`).
3. Event & Track explorer (`GET /events`, `GET /tracks`, site/time-range filters, `clock_sync_verified` warning banners).
4. Deterministic Case & Review workspace (`GET/POST/PATCH /cases`, `GET /events/{id}/timeline`, `POST /events/{id}/review`, `GET /evidence/{id}` with explicit `unavailable`/`expired` states).
5. Governance views (`GET /events/export`, `GET /audit-logs`, `GET /outbox` for `Exporter` / `Admin` roles).
6. Isolated, read-only RAG + Local LLM Assistant module (consuming only permitted SOPs and authorized API records).

### Exact First Files Person 4 Should Inspect
- `docs/handover/API_INTEGRATION_EXAMPLES.md` — Full `/api/v1` endpoint catalog + working curl/JSON examples.
- `docs/handover/DATABASE_INTEGRATION_GUIDE.md` — 17-table relational schema, enums, and state transitions.
- `docs/integrations/p1_p2_p3_contracts.md` — Canonical P1 → P2 → P3 contracts and privacy invariants.
- `docs/security/data_governance.md` — Data retention, redaction, licensing, and RAG privacy rules.
- `backend/app/schemas/` — Authoritative Pydantic v2 request/response schemas (or live `/api/v1/openapi.json`).

---

## 13. Mocked, Unconfigured & Deferred Integrations (Must Not Be Misrepresented in UI)

| Integration | Current State | Frontend Handling |
|---|---|---|
| **VMS / NVR** | `MockVMSAdapter` in dev/test; non-mock adapters return `503` (`unconfigured`) | Badge mock VMS clearly as simulated when `is_mock: true`. |
| **OIDC / SSO** | Adapter architecture implemented (`GET /api/v1/auth/sso/status` returns `deferred_unconfigured`, `/sso/authorize` returns `503`) | Check `/auth/sso/status`; hide or disable SSO button unless `configured: true`. |
| **PostgreSQL** | Primary target; SQLite used in local dev/CI tests | No frontend impact; backend abstracts SQLAlchemy DB URL. |
| **Video Clip Streaming** | Metadata & local storage existence checks implemented; signed VMS media proxy deferred | Render metadata/interval cleanly; respect `available: false` and `status`. |
| **Appearance Embeddings** | **Never persisted or returned by API** | Person 4 RAG/LLM index MUST NEVER ingest appearance features or raw PII. |

See [API Integration Examples](API_INTEGRATION_EXAMPLES.md) for copy-paste curl commands and exact JSON payloads.
