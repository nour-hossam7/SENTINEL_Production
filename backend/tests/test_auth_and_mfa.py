"""Tests for Authentication, Argon2id hashing, JWT rotation/revocation, MFA, and OIDC SSO."""
from __future__ import annotations

from datetime import timedelta
from urllib.parse import parse_qs, urlparse

import pyotp

from backend.app.core.config import Settings
from backend.app.core.security import create_access_token, hash_password, verify_password
from backend.app.models.auth import User
from backend.app.services.auth_service import AuthService
from backend.app.services.sso_service import OIDCProviderAdapter


def test_password_hashing_uses_argon2id_and_never_stores_plaintext(backend_env):
    hashed = hash_password("StrongPass123!")
    assert hashed.startswith("$argon2id$")
    assert "StrongPass123!" not in hashed
    assert verify_password("StrongPass123!", hashed) is True
    assert verify_password("WrongPass123!", hashed) is False


def test_registration_assigns_viewer_only_and_rejects_duplicates(backend_env):
    client = backend_env["client"]
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "username": "new_analyst",
            "email": "new.analyst@sentinel.example.com",
            "password": "NewUserPass123!",
            "full_name": "New Analyst",
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["username"] == "new_analyst"
    assert data["roles"] == ["Viewer"]
    assert "password" not in data
    assert "password_hash" not in data

    dup = client.post(
        "/api/v1/auth/register",
        json={
            "username": "new_analyst",
            "email": "other@sentinel.example.com",
            "password": "NewUserPass123!",
        },
    )
    assert dup.status_code == 409


def test_login_invalid_credentials_and_account_lockout(backend_env):
    client = backend_env["client"]
    # max_login_failures is 3 in test settings
    for _ in range(3):
        r = client.post("/api/v1/auth/login", json={"username": "viewer_user", "password": "BadPassword123!"})
        assert r.status_code == 401

    locked = client.post("/api/v1/auth/login", json={"username": "viewer_user", "password": "ViewerPass123!"})
    assert locked.status_code == 401
    assert locked.json()["error"]["code"] == "account_locked"


def test_expired_invalid_and_wrong_type_jwt_tokens_are_rejected(backend_env):
    client = backend_env["client"]
    settings = backend_env["settings"]

    expired_token, _, _ = create_access_token(
        subject="1",
        username="admin_user",
        roles=["Admin"],
        settings=settings,
        expires_delta=timedelta(seconds=-10),
    )
    r_exp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
    assert r_exp.status_code == 401
    assert r_exp.json()["error"]["code"] == "token_expired"

    r_bad = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer not.a.valid.jwt"})
    assert r_bad.status_code == 401
    assert r_bad.json()["error"]["code"] == "invalid_token"

    # Using a refresh token where an access token is required must fail.
    login_resp = client.post("/api/v1/auth/login", json={"username": "admin_user", "password": "AdminPass123!"})
    refresh_tok = login_resp.json()["refresh_token"]
    r_wrong_type = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {refresh_tok}"})
    assert r_wrong_type.status_code == 401
    assert r_wrong_type.json()["error"]["code"] == "invalid_token_type"


def test_refresh_token_rotation_replay_detection_and_logout_revocation(backend_env):
    client = backend_env["client"]
    login_resp = client.post("/api/v1/auth/login", json={"username": "operator_user", "password": "OperatorPass123!"})
    assert login_resp.status_code == 200
    tok1 = login_resp.json()

    # Rotate refresh token once
    rot = client.post("/api/v1/auth/refresh", json={"refresh_token": tok1["refresh_token"]})
    assert rot.status_code == 200
    tok2 = rot.json()
    assert tok2["refresh_token"] != tok1["refresh_token"]

    # Replaying rotated old refresh token must fail AND revoke the entire family (including tok2)
    replay = client.post("/api/v1/auth/refresh", json={"refresh_token": tok1["refresh_token"]})
    assert replay.status_code == 401
    assert replay.json()["error"]["code"] == "token_revoked"

    tok2_after_replay = client.post("/api/v1/auth/refresh", json={"refresh_token": tok2["refresh_token"]})
    assert tok2_after_replay.status_code == 401

    # Fresh login + logout revokes the refresh session
    login2 = client.post("/api/v1/auth/login", json={"username": "operator_user", "password": "OperatorPass123!"}).json()
    out = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {login2['access_token']}"},
        json={"refresh_token": login2["refresh_token"]},
    )
    assert out.status_code == 200
    assert out.json()["details"]["revoked_sessions"] == 1

    post_logout_refresh = client.post("/api/v1/auth/refresh", json={"refresh_token": login2["refresh_token"]})
    assert post_logout_refresh.status_code == 401


def test_password_change_and_password_reset_architecture(backend_env, auth_headers_factory):
    client = backend_env["client"]
    db_manager = backend_env["db_manager"]
    settings = backend_env["settings"]

    login_data = client.post("/api/v1/auth/login", json={"username": "reviewer_user", "password": "ReviewerPass123!"}).json()
    headers = {"Authorization": f"Bearer {login_data['access_token']}"}

    # Change password revokes old refresh token
    chg = client.post(
        "/api/v1/auth/change-password",
        headers=headers,
        json={"current_password": "ReviewerPass123!", "new_password": "UpdatedReviewPass456!"},
    )
    assert chg.status_code == 200
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": login_data["refresh_token"]}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"username": "reviewer_user", "password": "ReviewerPass123!"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"username": "reviewer_user", "password": "UpdatedReviewPass456!"}).status_code == 200

    # Password reset flow via service token + public confirm endpoint
    with db_manager.session_factory() as db:
        reset_token = AuthService(db, settings).request_password_reset(email="reviewer@sentinel.local")
    assert reset_token is not None

    confirm = client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"reset_token": reset_token, "new_password": "FinalResetPass789!"},
    )
    assert confirm.status_code == 200
    # Reusing reset token must fail
    reuse = client.post(
        "/api/v1/auth/password-reset/confirm",
        json={"reset_token": reset_token, "new_password": "AnotherPass789!"},
    )
    assert reuse.status_code == 401
    assert client.post("/api/v1/auth/login", json={"username": "reviewer_user", "password": "FinalResetPass789!"}).status_code == 200


def test_totp_mfa_enrollment_enable_login_recovery_and_disable(backend_env, auth_headers_factory):
    client = backend_env["client"]
    headers = auth_headers_factory("admin_user", "AdminPass123!")

    enroll = client.post("/api/v1/auth/mfa/enroll", headers=headers)
    assert enroll.status_code == 200
    uri = enroll.json()["provisioning_uri"]
    assert uri.startswith("otpauth://totp/")
    secret = parse_qs(urlparse(uri).query)["secret"][0]

    # Invalid code fails enable
    bad_en = client.post("/api/v1/auth/mfa/enable", headers=headers, json={"code": "000000"})
    assert bad_en.status_code == 401

    totp = pyotp.TOTP(secret)
    en = client.post("/api/v1/auth/mfa/enable", headers=headers, json={"code": totp.now()})
    assert en.status_code == 200
    recovery_codes = en.json()["recovery_codes"]
    assert len(recovery_codes) == 8

    # /auth/me must NEVER leak MFA secret
    me = client.get("/api/v1/auth/me", headers=headers).json()
    assert me["mfa_enabled"] is True
    assert "mfa_secret" not in str(me)
    assert secret not in str(me)

    # Login without code is rejected with mfa_required
    no_code = client.post("/api/v1/auth/login", json={"username": "admin_user", "password": "AdminPass123!"})
    assert no_code.status_code == 401
    assert no_code.json()["error"]["code"] == "mfa_required"

    # Login with valid TOTP succeeds
    with_totp = client.post(
        "/api/v1/auth/login",
        json={"username": "admin_user", "password": "AdminPass123!", "totp_code": totp.now()},
    )
    assert with_totp.status_code == 200
    assert with_totp.json()["mfa_verified"] is True

    # Login with one-time recovery code succeeds once and cannot be reused
    first_recovery = recovery_codes[0]
    with_rec = client.post(
        "/api/v1/auth/login",
        json={"username": "admin_user", "password": "AdminPass123!", "totp_code": first_recovery},
    )
    assert with_rec.status_code == 200
    reuse_rec = client.post(
        "/api/v1/auth/login",
        json={"username": "admin_user", "password": "AdminPass123!", "totp_code": first_recovery},
    )
    assert reuse_rec.status_code == 401

    # Disable MFA requires valid password + code
    dis = client.post(
        "/api/v1/auth/mfa/disable",
        headers=headers,
        json={"password": "AdminPass123!", "code": totp.now()},
    )
    assert dis.status_code == 200
    assert client.get("/api/v1/auth/me", headers=headers).json()["mfa_enabled"] is False


def test_oidc_sso_reports_unconfigured_honestly_and_builds_pkce_when_configured(backend_env):
    client = backend_env["client"]
    status_resp = client.get("/api/v1/auth/sso/status")
    assert status_resp.status_code == 200
    body = status_resp.json()
    assert body["configured"] is False
    assert body["status"] == "deferred_unconfigured"
    assert len(body["missing_requirements"]) >= 4

    auth_resp = client.get("/api/v1/auth/sso/authorize")
    assert auth_resp.status_code == 503

    configured_settings = Settings(
        env="test",
        database_url=backend_env["db_url"],
        oidc_enabled=True,
        oidc_provider_name="okta-example",
        oidc_issuer_url="https://idp.example.com/oauth2/default",
        oidc_client_id="sentinel-client",
        oidc_client_secret="placeholder-secret",
        oidc_redirect_uri="https://sentinel.example.com/api/v1/auth/sso/callback",
    )
    adapter = OIDCProviderAdapter(configured_settings)
    assert adapter.is_configured is True
    req = adapter.build_authorization_request()
    assert "code_challenge_method=S256" in req.authorization_url
    assert req.state in req.authorization_url

    mapped = adapter.map_verified_claims(
        {"sub": "oidc-sub-99", "email": "Alice@Example.com", "name": "Alice Smith", "email_verified": True}
    )
    assert mapped.email == "alice@example.com"
    assert mapped.subject == "oidc-sub-99"
    assert mapped.email_verified is True
