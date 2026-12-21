"""Authentication, JWT session, password lifecycle, MFA, and OIDC SSO endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.orm import Session

from ....core.config import Settings
from ....core.permissions import get_app_settings, get_current_user, get_db_session
from ....models.auth import User
from ....schemas.auth import (
    ChangePasswordRequest,
    CurrentUserResponse,
    LoginRequest,
    LogoutRequest,
    MFADisableRequest,
    MFAEnableResponse,
    MFAEnrollResponse,
    MFAVerifyRequest,
    OIDCAuthorizeResponse,
    OIDCStatusResponse,
    PasswordResetConfirmIn,
    PasswordResetRequestIn,
    PasswordResetRequestOut,
    RefreshRequest,
    RegisterRequest,
    TokenResponse,
)
from ....schemas.common import MessageResponse
from ....services.auth_service import AuthService
from ....services.sso_service import OIDCProviderAdapter

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _user_to_me(user: User) -> CurrentUserResponse:
    return CurrentUserResponse(
        id=user.id,
        username=user.username,
        email=user.email,
        full_name=user.full_name,
        is_active=user.is_active,
        is_verified=user.is_verified,
        mfa_enabled=user.mfa_enabled,
        roles=user.role_names,
        permissions=sorted(user.permission_names),
        allowed_sites=list(user.allowed_sites) if user.allowed_sites is not None else None,
        created_at=user.created_at,
        last_login_at=user.last_login_at,
    )


@router.post("/register", response_model=CurrentUserResponse, status_code=status.HTTP_201_CREATED)
def register(
    payload: RegisterRequest,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CurrentUserResponse:
    svc = AuthService(db, settings)
    user = svc.register(
        username=payload.username,
        email=payload.email,
        password=payload.password,
        full_name=payload.full_name,
    )
    return _user_to_me(user)


@router.post("/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    request: Request,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    svc = AuthService(db, settings)
    tokens = svc.login(
        username=payload.username,
        password=payload.password,
        totp_code=payload.totp_code,
        user_agent=request.headers.get("User-Agent"),
        ip_address=request.client.host if request.client else None,
    )
    return TokenResponse(
        access_token=tokens["access_token"],
        refresh_token=tokens["refresh_token"],
        token_type=tokens["token_type"],
        expires_in_seconds=tokens["expires_in_seconds"],
        mfa_verified=tokens["mfa_verified"],
    )


@router.post("/refresh", response_model=TokenResponse)
def refresh_token(
    payload: RefreshRequest,
    request: Request,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> TokenResponse:
    svc = AuthService(db, settings)
    tokens = svc.refresh(
        refresh_token=payload.refresh_token,
        user_agent=request.headers.get("User-Agent"),
        ip_address=request.client.host if request.client else None,
    )
    return TokenResponse(
        access_token=tokens["access_token"],
        refresh_token=tokens["refresh_token"],
        token_type=tokens["token_type"],
        expires_in_seconds=tokens["expires_in_seconds"],
        mfa_verified=tokens["mfa_verified"],
    )


@router.post("/logout", response_model=MessageResponse)
def logout(
    payload: LogoutRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> MessageResponse:
    svc = AuthService(db, settings)
    revoked = svc.logout(
        user=current_user,
        refresh_token=payload.refresh_token,
        revoke_all_sessions=payload.revoke_all_sessions,
    )
    return MessageResponse(message="Logged out successfully", details={"revoked_sessions": revoked})


@router.get("/me", response_model=CurrentUserResponse)
def get_me(current_user: User = Depends(get_current_user)) -> CurrentUserResponse:
    return _user_to_me(current_user)


@router.post("/change-password", response_model=MessageResponse)
def change_password(
    payload: ChangePasswordRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> MessageResponse:
    svc = AuthService(db, settings)
    svc.change_password(
        user=current_user,
        current_password=payload.current_password,
        new_password=payload.new_password,
    )
    return MessageResponse(message="Password updated and existing refresh sessions revoked")


@router.post("/password-reset/request", response_model=PasswordResetRequestOut)
def request_password_reset(
    payload: PasswordResetRequestIn,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> PasswordResetRequestOut:
    svc = AuthService(db, settings)
    svc.request_password_reset(email=payload.email)
    # Generic message prevents account enumeration.
    return PasswordResetRequestOut(
        message="If an active account matches the email address, password reset instructions have been initiated",
        reset_initiated=True,
    )


@router.post("/password-reset/confirm", response_model=MessageResponse)
def confirm_password_reset(
    payload: PasswordResetConfirmIn,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> MessageResponse:
    svc = AuthService(db, settings)
    svc.confirm_password_reset(reset_token=payload.reset_token, new_password=payload.new_password)
    return MessageResponse(message="Password reset completed")


@router.post("/mfa/enroll", response_model=MFAEnrollResponse)
def enroll_mfa(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> MFAEnrollResponse:
    svc = AuthService(db, settings)
    data = svc.enroll_mfa(user=current_user)
    return MFAEnrollResponse(**data)


@router.post("/mfa/enable", response_model=MFAEnableResponse)
def enable_mfa(
    payload: MFAVerifyRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> MFAEnableResponse:
    svc = AuthService(db, settings)
    recovery_codes = svc.enable_mfa(user=current_user, code=payload.code)
    return MFAEnableResponse(
        mfa_enabled=True,
        recovery_codes=recovery_codes,
        message="MFA enabled; store recovery codes securely as they are shown only once",
    )


@router.post("/mfa/verify", response_model=MessageResponse)
def verify_mfa(
    payload: MFAVerifyRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> MessageResponse:
    svc = AuthService(db, settings)
    svc.verify_mfa(user=current_user, code=payload.code)
    return MessageResponse(message="MFA code verified")


@router.post("/mfa/disable", response_model=MessageResponse)
def disable_mfa(
    payload: MFADisableRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> MessageResponse:
    svc = AuthService(db, settings)
    svc.disable_mfa(user=current_user, password=payload.password, code=payload.code)
    return MessageResponse(message="MFA disabled")


@router.get("/sso/status", response_model=OIDCStatusResponse)
def sso_status(settings: Settings = Depends(get_app_settings)) -> OIDCStatusResponse:
    adapter = OIDCProviderAdapter(settings)
    return OIDCStatusResponse(**adapter.status_summary())


@router.get("/sso/authorize", response_model=OIDCAuthorizeResponse)
def sso_authorize(settings: Settings = Depends(get_app_settings)) -> OIDCAuthorizeResponse:
    adapter = OIDCProviderAdapter(settings)
    req = adapter.build_authorization_request()
    return OIDCAuthorizeResponse(
        authorization_url=req.authorization_url,
        state=req.state,
        code_challenge=req.code_challenge,
        code_challenge_method=req.code_challenge_method,
        provider_name=req.provider_name,
    )
