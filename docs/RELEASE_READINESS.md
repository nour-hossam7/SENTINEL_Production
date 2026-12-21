# SENTINEL Production — Release Readiness & Manifest (Up to Person 3)

- **Release Baseline:** Person 1 + Person 2 + Person 3 Software Baseline (`feature/person-3-backend-security`)
- **Person 4 Status:** **Not Started** (Frontend, Dashboard, RAG & AI Assistant intentionally unimplemented)
- **Overall Release Verdict:** **READY FOR PERSON 4 DEVELOPMENT HANDOVER — NOT PRODUCTION DEPLOYMENT READY** (pending external PostgreSQL, OIDC IdP, vendor VMS, real-site CV validation, TLS/secrets hardening, and licensing clearance).

---

## 1. Software & Environment Release Manifest

| Component | Verified Value / Reference |
|---|---|
| Verified Python runtime | Python **3.12.16** (3.11/3.12 supported; 3.13/3.14 untested) |
| Core CV / P1 / P2 manifest | `requirements.txt` (`ultralytics==8.4.235`, `lap>=0.5.12,<0.6`, `opencv-python>=4.8,<6`, `imageio-ffmpeg>=0.5,<1`, `streamlit>=1.38,<2`, `psutil>=5.9,<8`) |
| Backend / P3 runtime manifest | `requirements-backend.txt` (`fastapi>=0.115,<1`, `uvicorn>=0.30,<1`, `pydantic>=2.9,<3`, `pydantic-settings>=2.6,<3`, `SQLAlchemy>=2.0.35,<3`, `alembic>=1.14,<2`, `psycopg[binary]>=3.2,<4`, `PyJWT[crypto]>=2.9,<3`, `argon2-cffi>=23.1,<26`, `pyotp>=2.9,<3`, `cryptography>=42.0,<55`) |
| Development & QA test manifest | `requirements-test.txt` (`pytest>=8,<10`, `httpx>=0.27,<1`) |
| CV lockfile snapshots | `configs/requirements-cv.lock.txt`, `configs/requirements-full.lock.txt` |
| Model manifest & checksum | `configs/model_manifest.json` — `models/yolo11n.pt` (local-only, gitignored; expected size `5,613,764` bytes; SHA-256 `0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1`; never auto-downloaded) |
| Video encoder | Bundled `imageio-ffmpeg` (`libx264=yes` verified via `scripts/validate_setup.py`) |
| Database schema revision | Alembic `0002_add_cases_and_site_scope` (17 domain tables + `alembic_version`, PostgreSQL primary target) |
| REST API contract | `/api/v1` (OpenAPI 3.1: `49` paths / `59` operations; 5 roles / 21 permissions + `allowed_sites` site scoping) |

---

## 2. Licensing & Governance Notes

- **Ultralytics (`ultralytics==8.4.235`, YOLO11n weights, `BYTETracker`):** Published under **AGPL-3.0** or **Ultralytics Enterprise** commercial license (`https://www.ultralytics.com/license`). Commercial or closed-source deployment requires explicit legal/governance clearance.
- **CITIC-MTMC Dataset (`data/CITIC/`):** Research recordings licensed under **CC BY-NC-SA 4.0** (non-commercial, attribution, share-alike; dataset code under MIT). Must be replaced by independently authorized site footage for commercial pilots.
- **Person 3 Backend Stack:** FastAPI (MIT), Pydantic (MIT), SQLAlchemy (MIT), Alembic (MIT), psycopg (LGPL-3.0), PyJWT (MIT), argon2-cffi (MIT), pyotp (MIT), cryptography (Apache-2.0 / BSD). Review LGPL dynamic-linking/distribution obligations for `psycopg[binary]` where applicable.

---

## 3. Mandatory Pre-Production Gates (Deferred External Infrastructure)

1. **Live PostgreSQL Verification:** Run `alembic -c backend/alembic.ini upgrade head`, concurrency/pool tests, and a verified `scripts/backup_postgres.sh` + `scripts/restore_postgres.sh` drill with encrypted off-host storage.
2. **Real OIDC Identity Provider:** Configure `SENTINEL_OIDC_*` against an enterprise IdP, implement live JWKS validation & `/api/v1/auth/sso/callback`, and verify end-to-end SSO login.
3. **Real Vendor VMS / NVR Integration:** Implement a verified vendor `VMSAdapter` subclass (note: `SENTINEL_ENV=production` explicitly blocks `SENTINEL_VMS_ADAPTER=mock`) and test clip resolution, unavailable recordings, and credential rotation.
4. **Secrets & Transport Security:** Inject `SENTINEL_JWT_SECRET_KEY`, `SENTINEL_MFA_ENCRYPTION_KEY`, and DB credentials from a secrets manager; terminate TLS at reverse proxy; enable rate limiting.
5. **Real-World CV & Multi-Camera Validation:** Stage local `models/yolo11n.pt` + 2D annotated footage for real `mAP`/`IDF1`/`HOTA`, calibrate Person 2 thresholds on consented pilot footage with vetted local person-ReID weights, and benchmark on target GPU/camera hardware.
6. **Person 4 Completion:** Build the Frontend Dashboard, RAG SOP pipeline, and AI Assistant on top of `docs/handover/PERSON_4_BACKEND_HANDOVER.md` while keeping the deterministic review workflow independent of LLM health.
