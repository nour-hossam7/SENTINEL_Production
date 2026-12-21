# SENTINEL Production — Backend Architecture (Person 3)

## 1. Architectural Overview

The Person 3 backend is implemented as a modular monolith under `backend/` using **FastAPI**, **Pydantic v2**, **SQLAlchemy 2.x**, **Alembic**, **PostgreSQL** (primary production database), and **JWT/Argon2id/TOTP** security primitives.

It sits cleanly downstream of Person 1 (`video_processing/`, `live_bridge.py`, `citic_core.py`) and Person 2 (`multi_camera_intelligence/`). Database writes and REST API operations remain completely isolated from latency-sensitive video capture and ByteTrack inference loops.

```mermaid
flowchart LR
  subgraph P1P2["Person 1 & Person 2 (Unmodified)"]
    LIVE[live_bridge.py] --> BJSON[bridge_status.json]
    LIVE --> EVSQL[events.sqlite3]
    P2[multi_camera_intelligence] --> LIVE
  end

  subgraph P3["Person 3 Backend (backend/app/)"]
    MW[CorrelationId + CORS Middleware] --> API[FastAPI /api/v1 Routers]
    API --> AUTH[Auth / RBAC / MFA / OIDC]
    API --> ING[IngestionService Adapter]
    API --> REV[ReviewService]
    API --> EVD[EvidenceService]
    API --> CAM[CameraService]
    API --> AUD[AuditService Append-Only]
    ING --> REPO[SQLAlchemy 2.x Repositories]
    REV --> REPO
    EVD --> REPO
    CAM --> REPO
    AUD --> REPO
    REPO --> PG[(PostgreSQL / SQLite Test DB)]
    PG --> OB[OutboxWorker]
    API --> VMS[VMSAdapter Interface / MockVMSAdapter]
  end

  BJSON -. non-blocking read .-> CAM
  BJSON -. sync-bridge .-> ING
  EVSQL -. read-only import .-> ING
```

## 2. Module Responsibilities

| Module Path | Responsibility |
|---|---|
| `backend/app/main.py` | FastAPI application factory (`create_app`), lifespan VMS hook, CORS, `CorrelationIdMiddleware`, centralized exception handlers, OpenAPI `/api/v1/docs`, `/health`, and `/ready`. |
| `backend/app/core/config.py` | Environment-driven `Settings` (`SENTINEL_*` prefix). Rejects weak/placeholder JWT secrets in `staging`/`production`. |
| `backend/app/core/security.py` | Argon2id password hashing, password policy checks, short-lived JWT access tokens, rotating refresh tokens, Fernet MFA secret encryption, RFC 6238 TOTP, and recovery-code hashing. |
| `backend/app/core/permissions.py` | Deny-by-default server-side RBAC matrix (`Admin`, `Operator`, `Reviewer`, `Viewer`) and reusable `require_permissions(...)` FastAPI dependencies. |
| `backend/app/core/exceptions.py` | Domain exception hierarchy mapped to consistent structured JSON errors with correlation IDs. |
| `backend/app/core/logging.py` | Structured JSON logging with automatic redaction of passwords, tokens, RTSP credentials, and `appearance_feature` vectors. |
| `backend/app/middleware/correlation.py` | Propagates/generates `X-Request-ID` across logs, error envelopes, audit records, and outbox rows. |
| `backend/app/db/` | SQLAlchemy 2.x `Base`, PostgreSQL connection-pooled `DatabaseManager`, idempotent RBAC `seed_rbac_defaults()`, and Alembic migrations (`migrations/`). |
| `backend/app/models/` | Normalized relational ORM models (`auth.py`, `surveillance.py`, `reliability.py`). |
| `backend/app/schemas/` | Pydantic v2 request/response contracts preventing internal ORM model exposure or secret leakage. |
| `backend/app/repositories/` | Encapsulated SQLAlchemy 2.x queries with `selectinload` (avoiding N+1), pagination, and append-only audit access. |
| `backend/app/services/` | Business logic for `AuthService`, `OIDCProviderAdapter`, `CameraService`, `IngestionService`, `ReviewService`, `EvidenceService`, `AuditService`, and `OutboxProcessor`. |
| `backend/app/integrations/vms/` | Provider-independent `VMSAdapter` ABC, deterministic `MockVMSAdapter`, and config-based factory. |
| `backend/app/workers/outbox_worker.py` | Isolated transactional outbox polling worker (`python -m backend.app.workers.outbox_worker`). |

## 3. Isolation & Reliability Guarantees

- **Zero coupling to Person 1 capture threads:** `CameraService` and `IngestionService` consume `bridge_status.json` and `events.sqlite3` (read-only URI mode) or HTTP ingestion asynchronously, never executing synchronous DB queries inside capture or tracker callbacks.
- **Transactional atomicity:** Event ingestion persists `EventRecord`, associated `EvidenceRecord`s, `OutboxEvent`, and `AuditLog` in a single database transaction.
- **Bounded operations:** All collection endpoints enforce `limit` (`1..200`) and `offset`, and `OutboxWorker` processes bounded batches (`SENTINEL_OUTBOX_BATCH_SIZE`).
