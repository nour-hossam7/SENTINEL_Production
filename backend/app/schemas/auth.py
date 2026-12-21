"""Authentication, JWT, password management, MFA, and OIDC SSO Pydantic schemas."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: EmailStr
    password: str = Field(min_length=10, max_length=128)
    full_name: Optional[str] = Field(default=None, max_length=150)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=128)
    totp_code: Optional[str] = Field(default=None, max_length=32)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    mfa_verified: bool = False


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=10)


class LogoutRequest(BaseModel):
    refresh_token: Optional[str] = None
    revoke_all_sessions: bool = False


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=10, max_length=128)


class PasswordResetRequestIn(BaseModel):
    email: EmailStr


class PasswordResetRequestOut(BaseModel):
    message: str
    # Reset token is never returned in production; only exposed in test/dev hook if explicitly configured.
    reset_initiated: bool = True


class PasswordResetConfirmIn(BaseModel):
    reset_token: str = Field(min_length=16, max_length=256)
    new_password: str = Field(min_length=10, max_length=128)


class MFAEnrollResponse(BaseModel):
    """Returned once during enrollment; secret is never exposed again after enrollment."""

    provisioning_uri: str
    issuer: str
    account_name: str
    mfa_enabled: bool = False


class MFAVerifyRequest(BaseModel):
    code: str = Field(min_length=6, max_length=32)


class MFAEnableResponse(BaseModel):
    mfa_enabled: bool
    recovery_codes: list[str]
    message: str


class MFADisableRequest(BaseModel):
    password: str = Field(min_length=1, max_length=128)
    code: str = Field(min_length=6, max_length=32)


class OIDCStatusResponse(BaseModel):
    enabled: bool
    configured: bool
    provider_name: str
    issuer_url: Optional[str] = None
    status: str
    missing_requirements: list[str] = Field(default_factory=list)


class OIDCAuthorizeResponse(BaseModel):
    authorization_url: str
    state: str
    code_challenge: str
    code_challenge_method: str = "S256"
    provider_name: str


class CurrentUserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    full_name: Optional[str] = None
    is_active: bool
    is_verified: bool
    mfa_enabled: bool
    roles: list[str]
    permissions: list[str]
    allowed_sites: Optional[list[str]] = None
    created_at: datetime
    last_login_at: Optional[datetime] = None
