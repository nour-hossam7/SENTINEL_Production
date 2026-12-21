# SENTINEL Production — Authentication, Authorization, MFA & SSO (Person 3)

## 1. Password Authentication & Session Security

- **Password Hashing:** **Argon2id** via `argon2-cffi` (`time_cost=2`, `memory_cost=65536` KiB, `parallelism=2`). Plaintext passwords are never stored or logged.
- **Password Policy:** Minimum 10 characters (max 128) containing uppercase, lowercase, and numeric characters.
- **Login Failure Lockout:** Consecutive failed login attempts are counted per user (`users.failed_login_attempts`); exceeding `SENTINEL_MAX_LOGIN_FAILURES` temporarily locks login for `SENTINEL_LOGIN_LOCKOUT_MINUTES`.
- **Password Change & Reset:** Changing or resetting a password validates policy, updates the Argon2id hash, and immediately revokes all active refresh token sessions. Password reset tokens are single-use, time-bounded, and stored strictly as SHA-256 hashes (`password_reset_tokens`).

## 2. JWT Access Tokens & Refresh Token Rotation

- **Secrets:** Loaded strictly from `SENTINEL_JWT_SECRET_KEY`. Startup fails fast in `staging` and `production` if the secret is missing, shorter than 32 characters, or contains placeholder markers (`CHANGE_ME`, etc.).
- **Access Tokens:** Short-lived (`SENTINEL_ACCESS_TOKEN_EXPIRE_MINUTES`, default 15 min) signed JWTs with `sub`, `username`, `roles`, `type="access"`, `mfa_verified`, `jti`, `iat`, `exp`.
- **Refresh Tokens:** Signed JWTs (`type="refresh"`) tracked in `refresh_token_sessions` by `token_jti`, SHA-256 `token_hash`, and `token_family_id`.
- **Rotation & Replay Detection:** Calling `POST /api/v1/auth/refresh` atomically revokes the presented refresh token and issues a new pair in the same family. If an already-revoked refresh token is replayed, `AuthService` immediately revokes the **entire token family** and logs an `auth.refresh_reuse_detected` security audit record.
- **Logout:** `POST /api/v1/auth/logout` revokes the presented refresh session (or all user sessions when `revoke_all_sessions=true`).

## 3. Multi-Factor Authentication (TOTP MFA)

Implemented with RFC 6238 TOTP (`pyotp`) and Fernet encryption-at-rest (`cryptography.fernet.Fernet` keyed by `SENTINEL_MFA_ENCRYPTION_KEY`):

1. `POST /api/v1/auth/mfa/enroll` — Generates a random Base32 TOTP secret, encrypts it at rest, and returns an `otpauth://totp/...` provisioning URI once without enabling MFA yet.
2. `POST /api/v1/auth/mfa/enable` — Verifies a 6-digit TOTP code, enables MFA, and generates 8 single-use recovery codes (stored strictly as SHA-256 hashes; shown once).
3. `POST /api/v1/auth/login` — When `mfa_enabled=true`, requires a valid `totp_code` (or unused recovery code); returns `401` (`mfa_required` / `invalid_mfa_code`) otherwise.
4. `POST /api/v1/auth/mfa/verify` — Verifies a TOTP or recovery code for step-up checks.
5. `POST /api/v1/auth/mfa/disable` — Requires both current password and valid TOTP/recovery code.

MFA secrets are **never** exposed in `/auth/me`, `/users`, logs, or audit metadata.

## 4. Single Sign-On (OIDC SSO Adapter Architecture)

`backend/app/services/sso_service.py` implements a provider-independent OIDC Authorization Code + PKCE (`S256`) adapter (`OIDCProviderAdapter`):
- **Implemented:** Configuration validation (`GET /api/v1/auth/sso/status`), PKCE `S256` authorization URL & state generation (`GET /api/v1/auth/sso/authorize`), and verified claims mapping (`map_verified_claims`).
- **Deferred (External Infrastructure Required):** Connecting to a live Identity Provider (Okta, Azure AD / Entra ID, Keycloak, Auth0, etc.), live JWKS token signature verification, and production callback exchange require external IdP credentials (`SENTINEL_OIDC_ISSUER_URL`, `SENTINEL_OIDC_CLIENT_ID`, `SENTINEL_OIDC_CLIENT_SECRET`, `SENTINEL_OIDC_REDIRECT_URI`). When unconfigured, `/api/v1/auth/sso/status` honestly reports `status: "deferred_unconfigured"` and `/api/v1/auth/sso/authorize` returns `503`.

## 5. Role-Based Access Control (RBAC)

Server-side deny-by-default RBAC is enforced on every protected endpoint via `require_permissions(...)`. The role model satisfies the Technical Plan's four operational/governance roles (`Admin`, `Operator`, `Reviewer`, `Exporter`) while retaining `Viewer` as the least-privilege default for public self-registration:

| Role | Granted Permissions | Restrictions |
|---|---|---|
| **Admin** | All 21 permissions (`users:*`, `roles:*`, `cameras:*`, `observations:*`, `tracks:read`, `events:*`, `events:export`, `cases:*`, `evidence:*`, `evidence:export`, `audit:read`, `vms:read`, `system:manage`) | Cannot self-delete or self-deactivate; unrestricted across sites |
| **Operator** | `cameras:read`, `observations:read`, `observations:write`, `tracks:read`, `events:read`, `events:write`, `cases:read`, `cases:write`, `evidence:write`, `vms:read` | Cannot manage users/roles/cameras, review events, export events, or view audit logs |
| **Reviewer** | `cameras:read`, `tracks:read`, `events:read`, `events:review`, `cases:read`, `cases:write`, `evidence:read` | Cannot ingest or export events, manage users/roles/cameras, or view audit logs |
| **Exporter** | `cameras:read`, `tracks:read`, `events:read`, `events:export`, `cases:read`, `evidence:read`, `evidence:export` | Audited metadata export only (`GET /api/v1/events/export`, excluding appearance features); cannot submit reviews or manage users/roles |
| **Viewer** | `cameras:read`, `tracks:read`, `events:read`, `cases:read` | Strictly read-only; cannot write, review, export, view evidence, or view audit logs |

Self-registration (`POST /api/v1/auth/register`) assigns **only** the least-privilege `Viewer` role. Only `Admin` (`roles:write`) can create roles or change user role assignments.

### Site-Scoped Authorization (`allowed_sites`)
Users may optionally be assigned a site allowlist (`users.allowed_sites`, configured by `Admin` via `POST /api/v1/users` or `PATCH /api/v1/users/{id}`):
- `allowed_sites = null` (default): backward-compatible unrestricted site access.
- `allowed_sites = ["site_north"]`: non-admin users are strictly confined server-side to listed sites across `/api/v1/cases`, `/api/v1/events`, `/api/v1/events/export`, `/api/v1/events/{id}/timeline`, `/api/v1/events/{id}/review`, and `/api/v1/evidence/*`. Requests targeting unauthorized sites return HTTP `403` (`error.code == "site_access_denied"`).

In `SENTINEL_ENV=production`, both weak/placeholder `SENTINEL_JWT_SECRET_KEY` values and `SENTINEL_VMS_ADAPTER=mock` are rejected at startup.
