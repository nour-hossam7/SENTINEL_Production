"""Authentication, JWT session rotation, password lifecycle, and TOTP MFA service."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional
import uuid

from sqlalchemy.orm import Session

from ..core.config import Settings
from ..core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    ConflictError,
    DomainValidationError,
)
from ..core.security import (
    build_totp_provisioning_uri,
    create_access_token,
    create_refresh_token,
    decode_jwt_token,
    decrypt_mfa_secret,
    encrypt_mfa_secret,
    generate_recovery_codes,
    generate_secure_token,
    generate_totp_secret,
    hash_opaque_token,
    hash_password,
    password_needs_rehash,
    utcnow,
    validate_password_policy,
    verify_password,
    verify_totp_code,
)
from ..models.auth import PasswordResetToken, RefreshTokenSession, User
from ..repositories.users import RoleRepository, SessionRepository, UserRepository
from .audit_service import AuditService


def _ensure_aware(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


class AuthService:
    """Manages registration, login, JWT rotation/revocation, password changes, and TOTP MFA."""

    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings
        self.users = UserRepository(db)
        self.roles = RoleRepository(db)
        self.sessions = SessionRepository(db)
        self.audit = AuditService(db)

    def register(
        self,
        *,
        username: str,
        email: str,
        password: str,
        full_name: Optional[str] = None,
    ) -> User:
        if not self.settings.allow_self_registration:
            raise AuthorizationError("Self-registration is disabled by configuration")

        clean_username = username.strip()
        clean_email = email.strip().lower()
        validate_password_policy(password)

        if self.users.get_by_username(clean_username) is not None:
            raise ConflictError("Username is already registered")
        if self.users.get_by_email(clean_email) is not None:
            raise ConflictError("Email address is already registered")

        # Self-registration always receives the least-privilege Viewer role only.
        viewer_role = self.roles.get_by_name("Viewer")
        user = User(
            username=clean_username,
            email=clean_email,
            password_hash=hash_password(password),
            full_name=full_name,
            is_active=True,
            is_verified=False,
        )
        if viewer_role is not None:
            user.roles = [viewer_role]
        self.users.add(user)
        self.audit.record(
            action="auth.register",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
            metadata={"assigned_roles": user.role_names},
        )
        self.db.commit()
        return self.users.get_by_id(user.id) or user

    def _issue_token_pair(
        self,
        user: User,
        *,
        family_id: Optional[str] = None,
        mfa_verified: bool = False,
        user_agent: Optional[str] = None,
        ip_address: Optional[str] = None,
    ) -> dict:
        fam = family_id or uuid.uuid4().hex
        access_token, _access_jti, _access_exp = create_access_token(
            subject=str(user.id),
            username=user.username,
            roles=user.role_names,
            settings=self.settings,
            mfa_verified=mfa_verified,
        )
        refresh_token, refresh_jti, refresh_exp = create_refresh_token(
            subject=str(user.id),
            family_id=fam,
            settings=self.settings,
        )
        session_row = RefreshTokenSession(
            user_id=user.id,
            token_jti=refresh_jti,
            token_hash=hash_opaque_token(refresh_token),
            token_family_id=fam,
            is_revoked=False,
            expires_at=refresh_exp,
            user_agent=(user_agent or "")[:255] or None,
            ip_address=(ip_address or "")[:64] or None,
        )
        self.sessions.create_refresh_session(session_row)
        return {
            "access_token": access_token,
            "refresh_token": refresh_token,
            "token_type": "bearer",
            "expires_in_seconds": self.settings.access_token_expire_minutes * 60,
            "mfa_verified": mfa_verified,
            "refresh_jti": refresh_jti,
        }

    def _verify_mfa_code_or_recovery(self, user: User, code: str) -> bool:
        if not user.mfa_secret_encrypted:
            return False
        secret = decrypt_mfa_secret(user.mfa_secret_encrypted, self.settings)
        if verify_totp_code(secret, code):
            return True
        normalized = str(code or "").strip().upper()
        code_hash = hash_opaque_token(normalized)
        existing_hashes = list(user.mfa_recovery_hashes or [])
        if code_hash in existing_hashes:
            existing_hashes.remove(code_hash)
            user.mfa_recovery_hashes = existing_hashes
            return True
        return False

    def login(
        self,
        *,
        username: str,
        password: str,
        totp_code: Optional[str] = None,
        user_agent: Optional[str] = None,
        ip_address: Optional[str] = None,
    ) -> dict:
        identifier = username.strip()
        user = self.users.get_by_username(identifier) or self.users.get_by_email(identifier)
        now = utcnow()

        if user is None:
            self.audit.record(
                action="auth.login",
                resource_type="session",
                result="failure",
                actor_username=identifier[:64] or "anonymous",
                metadata={"reason": "invalid_credentials"},
                commit=True,
            )
            raise AuthenticationError("Invalid username or password")

        if not user.is_active:
            self.audit.record(
                action="auth.login",
                resource_type="user",
                resource_id=str(user.id),
                result="failure",
                actor=user,
                metadata={"reason": "account_inactive"},
                commit=True,
            )
            raise AuthenticationError("User account is inactive", error_code="inactive_account")

        locked_until = _ensure_aware(user.locked_until)
        if locked_until is not None and locked_until > now:
            self.audit.record(
                action="auth.login",
                resource_type="user",
                resource_id=str(user.id),
                result="failure",
                actor=user,
                metadata={"reason": "account_locked"},
                commit=True,
            )
            raise AuthenticationError("Account temporarily locked due to repeated login failures", error_code="account_locked")

        if not verify_password(password, user.password_hash):
            user.failed_login_attempts += 1
            if user.failed_login_attempts >= self.settings.max_login_failures:
                user.locked_until = now + timedelta(minutes=self.settings.login_lockout_minutes)
            self.audit.record(
                action="auth.login",
                resource_type="user",
                resource_id=str(user.id),
                result="failure",
                actor=user,
                metadata={"reason": "invalid_credentials", "failed_attempts": user.failed_login_attempts},
                commit=True,
            )
            raise AuthenticationError("Invalid username or password")

        mfa_verified = False
        if user.mfa_enabled:
            if not totp_code:
                self.audit.record(
                    action="auth.login",
                    resource_type="user",
                    resource_id=str(user.id),
                    result="failure",
                    actor=user,
                    metadata={"reason": "mfa_required"},
                    commit=True,
                )
                raise AuthenticationError("MFA verification code required", error_code="mfa_required")
            if not self._verify_mfa_code_or_recovery(user, totp_code):
                user.failed_login_attempts += 1
                self.audit.record(
                    action="auth.login",
                    resource_type="user",
                    resource_id=str(user.id),
                    result="failure",
                    actor=user,
                    metadata={"reason": "invalid_mfa_code"},
                    commit=True,
                )
                raise AuthenticationError("Invalid MFA verification code", error_code="invalid_mfa_code")
            mfa_verified = True

        if password_needs_rehash(user.password_hash):
            user.password_hash = hash_password(password)
        user.failed_login_attempts = 0
        user.locked_until = None
        user.last_login_at = now

        tokens = self._issue_token_pair(
            user,
            mfa_verified=mfa_verified,
            user_agent=user_agent,
            ip_address=ip_address,
        )
        self.audit.record(
            action="auth.login",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
            metadata={"mfa_verified": mfa_verified},
        )
        self.db.commit()
        return tokens

    def refresh(
        self,
        *,
        refresh_token: str,
        user_agent: Optional[str] = None,
        ip_address: Optional[str] = None,
    ) -> dict:
        payload = decode_jwt_token(refresh_token, self.settings, expected_type="refresh")
        jti = str(payload["jti"])
        family_id = str(payload.get("family", ""))
        now = utcnow()

        stored = self.sessions.get_by_jti(jti)
        if stored is None or stored.token_hash != hash_opaque_token(refresh_token):
            raise AuthenticationError("Refresh session not recognized", error_code="invalid_refresh_token")

        if stored.is_revoked:
            # Refresh token replay detected: revoke entire session family.
            self.sessions.revoke_family(stored.token_family_id, now)
            self.audit.record(
                action="auth.refresh_reuse_detected",
                resource_type="session",
                resource_id=stored.token_family_id,
                result="failure",
                actor_username=str(stored.user_id),
                metadata={"family_revoked": True},
                commit=True,
            )
            raise AuthenticationError("Refresh token has been revoked", error_code="token_revoked")

        expires_at = _ensure_aware(stored.expires_at)
        if expires_at is not None and expires_at <= now:
            stored.is_revoked = True
            stored.revoked_at = now
            self.db.commit()
            raise AuthenticationError("Refresh token has expired", error_code="token_expired")

        user = self.users.get_by_id(stored.user_id)
        if user is None or not user.is_active:
            stored.is_revoked = True
            stored.revoked_at = now
            self.db.commit()
            raise AuthenticationError("User account is unavailable", error_code="inactive_account")

        # Rotate refresh token atomically.
        new_tokens = self._issue_token_pair(
            user,
            family_id=family_id or stored.token_family_id,
            mfa_verified=user.mfa_enabled,
            user_agent=user_agent,
            ip_address=ip_address,
        )
        stored.is_revoked = True
        stored.revoked_at = now
        stored.replaced_by_jti = new_tokens["refresh_jti"]

        self.audit.record(
            action="auth.refresh",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
            metadata={"rotated": True},
        )
        self.db.commit()
        return new_tokens

    def logout(
        self,
        *,
        user: User,
        refresh_token: Optional[str] = None,
        revoke_all_sessions: bool = False,
    ) -> int:
        now = utcnow()
        revoked = 0
        if revoke_all_sessions or not refresh_token:
            revoked = self.sessions.revoke_all_for_user(user.id, now)
        else:
            stored = self.sessions.get_by_hash(hash_opaque_token(refresh_token))
            if stored is not None and stored.user_id == user.id and not stored.is_revoked:
                stored.is_revoked = True
                stored.revoked_at = now
                revoked = 1
        self.audit.record(
            action="auth.logout",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
            metadata={"revoked_sessions": revoked, "revoke_all": revoke_all_sessions},
        )
        self.db.commit()
        return revoked

    def change_password(self, *, user: User, current_password: str, new_password: str) -> None:
        if not verify_password(current_password, user.password_hash):
            self.audit.record(
                action="auth.change_password",
                resource_type="user",
                resource_id=str(user.id),
                result="failure",
                actor=user,
                metadata={"reason": "invalid_current_password"},
                commit=True,
            )
            raise AuthenticationError("Current password is incorrect")
        if current_password == new_password:
            raise DomainValidationError("New password must differ from current password")
        validate_password_policy(new_password)

        user.password_hash = hash_password(new_password)
        self.sessions.revoke_all_for_user(user.id, utcnow())
        self.audit.record(
            action="auth.change_password",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
            metadata={"sessions_revoked": True},
        )
        self.db.commit()

    def request_password_reset(self, *, email: str) -> Optional[str]:
        """Create a single-use hashed password reset token (returns token only for delivery adapters/tests)."""
        user = self.users.get_by_email(email.strip().lower())
        if user is None or not user.is_active:
            return None
        raw_token = generate_secure_token(32)
        reset_row = PasswordResetToken(
            user_id=user.id,
            token_hash=hash_opaque_token(raw_token),
            expires_at=utcnow() + timedelta(minutes=self.settings.password_reset_token_expire_minutes),
        )
        self.sessions.create_reset_token(reset_row)
        self.audit.record(
            action="auth.password_reset_requested",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
        )
        self.db.commit()
        return raw_token

    def confirm_password_reset(self, *, reset_token: str, new_password: str) -> None:
        validate_password_policy(new_password)
        now = utcnow()
        row = self.sessions.get_reset_token_by_hash(hash_opaque_token(reset_token))
        if row is None or row.used_at is not None:
            raise AuthenticationError("Invalid or already used password reset token")
        expires_at = _ensure_aware(row.expires_at)
        if expires_at is not None and expires_at <= now:
            raise AuthenticationError("Password reset token has expired")
        user = self.users.get_by_id(row.user_id)
        if user is None or not user.is_active:
            raise AuthenticationError("Account is unavailable")

        user.password_hash = hash_password(new_password)
        user.failed_login_attempts = 0
        user.locked_until = None
        row.used_at = now
        self.sessions.revoke_all_for_user(user.id, now)
        self.audit.record(
            action="auth.password_reset_confirmed",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
        )
        self.db.commit()

    def enroll_mfa(self, *, user: User) -> dict[str, object]:
        """Generate and encrypt a new TOTP secret without enabling MFA until verified."""
        secret = generate_totp_secret()
        user.mfa_secret_encrypted = encrypt_mfa_secret(secret, self.settings)
        user.mfa_enabled = False
        uri = build_totp_provisioning_uri(
            secret,
            account_name=user.email,
            issuer_name=self.settings.mfa_issuer_name,
        )
        self.audit.record(
            action="auth.mfa_enrolled",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
        )
        self.db.commit()
        return {
            "provisioning_uri": uri,
            "issuer": self.settings.mfa_issuer_name,
            "account_name": user.email,
            "mfa_enabled": False,
        }

    def enable_mfa(self, *, user: User, code: str) -> list[str]:
        if not user.mfa_secret_encrypted:
            raise DomainValidationError("MFA enrollment must be completed before enabling MFA")
        secret = decrypt_mfa_secret(user.mfa_secret_encrypted, self.settings)
        if not verify_totp_code(secret, code):
            self.audit.record(
                action="auth.mfa_enable",
                resource_type="user",
                resource_id=str(user.id),
                result="failure",
                actor=user,
                commit=True,
            )
            raise AuthenticationError("Invalid TOTP verification code", error_code="invalid_mfa_code")

        plain_codes, hashed_codes = generate_recovery_codes(8)
        user.mfa_enabled = True
        user.mfa_recovery_hashes = hashed_codes
        self.audit.record(
            action="auth.mfa_enable",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
            metadata={"recovery_codes_issued": len(plain_codes)},
        )
        self.db.commit()
        return plain_codes

    def verify_mfa(self, *, user: User, code: str) -> bool:
        if not user.mfa_enabled:
            raise DomainValidationError("MFA is not enabled for this user")
        ok = self._verify_mfa_code_or_recovery(user, code)
        self.audit.record(
            action="auth.mfa_verify",
            resource_type="user",
            resource_id=str(user.id),
            result="success" if ok else "failure",
            actor=user,
            commit=True,
        )
        if not ok:
            raise AuthenticationError("Invalid MFA verification code", error_code="invalid_mfa_code")
        return True

    def disable_mfa(self, *, user: User, password: str, code: str) -> None:
        if not user.mfa_enabled:
            raise DomainValidationError("MFA is already disabled")
        if not verify_password(password, user.password_hash):
            raise AuthenticationError("Invalid password")
        if not self._verify_mfa_code_or_recovery(user, code):
            raise AuthenticationError("Invalid MFA verification code", error_code="invalid_mfa_code")

        user.mfa_enabled = False
        user.mfa_secret_encrypted = None
        user.mfa_recovery_hashes = None
        self.audit.record(
            action="auth.mfa_disable",
            resource_type="user",
            resource_id=str(user.id),
            result="success",
            actor=user,
        )
        self.db.commit()
