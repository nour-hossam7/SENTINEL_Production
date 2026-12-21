"""Cryptographic security primitives: Argon2id passwords, JWT tokens, and TOTP MFA."""
from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import secrets
from typing import Any, Optional
import uuid

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from cryptography.fernet import Fernet, InvalidToken
import jwt
from jwt import InvalidTokenError
import pyotp

from .config import Settings
from .exceptions import AuthenticationError, DomainValidationError


_PASSWORD_HASHER = PasswordHasher(
    time_cost=2,
    memory_cost=65536,
    parallelism=2,
    hash_len=32,
    salt_len=16,
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def validate_password_policy(password: str) -> None:
    """Enforce baseline password strength policy."""
    if not isinstance(password, str) or len(password) < 10:
        raise DomainValidationError("Password must be at least 10 characters long")
    if len(password) > 128:
        raise DomainValidationError("Password must not exceed 128 characters")
    has_upper = any(ch.isupper() for ch in password)
    has_lower = any(ch.islower() for ch in password)
    has_digit = any(ch.isdigit() for ch in password)
    if not (has_upper and has_lower and has_digit):
        raise DomainValidationError("Password must contain uppercase, lowercase, and numeric characters")


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _PASSWORD_HASHER.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash in constant time."""
    if not plain_password or not password_hash:
        return False
    try:
        return _PASSWORD_HASHER.verify(password_hash, plain_password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def password_needs_rehash(password_hash: str) -> bool:
    try:
        return _PASSWORD_HASHER.check_needs_rehash(password_hash)
    except Exception:
        return False


def hash_opaque_token(token: str) -> str:
    """Compute SHA-256 hex digest for refresh tokens, reset tokens, and recovery codes."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_secure_token(nbytes: int = 32) -> str:
    return secrets.token_urlsafe(nbytes)


def create_access_token(
    *,
    subject: str,
    username: str,
    roles: list[str],
    settings: Settings,
    expires_delta: Optional[timedelta] = None,
    mfa_verified: bool = False,
) -> tuple[str, str, datetime]:
    """Create a short-lived signed JWT access token."""
    now = utcnow()
    exp = now + (expires_delta or timedelta(minutes=settings.access_token_expire_minutes))
    jti = uuid.uuid4().hex
    payload: dict[str, Any] = {
        "sub": str(subject),
        "username": username,
        "roles": sorted(set(roles)),
        "type": "access",
        "mfa_verified": bool(mfa_verified),
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return token, jti, exp


def create_refresh_token(
    *,
    subject: str,
    family_id: str,
    settings: Settings,
    expires_delta: Optional[timedelta] = None,
) -> tuple[str, str, datetime]:
    """Create a signed JWT refresh token tied to a rotation family."""
    now = utcnow()
    exp = now + (expires_delta or timedelta(days=settings.refresh_token_expire_days))
    jti = uuid.uuid4().hex
    payload: dict[str, Any] = {
        "sub": str(subject),
        "family": family_id,
        "type": "refresh",
        "jti": jti,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return token, jti, exp


def decode_jwt_token(token: str, settings: Settings, *, expected_type: str) -> dict[str, Any]:
    """Verify JWT signature, expiration, and token type."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp", "iat", "jti", "type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Token has expired", error_code="token_expired") from exc
    except InvalidTokenError as exc:
        raise AuthenticationError("Invalid authentication token", error_code="invalid_token") from exc

    if payload.get("type") != expected_type:
        raise AuthenticationError("Unexpected token type", error_code="invalid_token_type")
    return payload


def _build_fernet(settings: Settings) -> Fernet:
    raw_key = (settings.mfa_encryption_key or "").strip()
    if raw_key:
        try:
            return Fernet(raw_key.encode("utf-8"))
        except Exception as exc:
            raise DomainValidationError("Invalid SENTINEL_MFA_ENCRYPTION_KEY format") from exc
    derived = base64.urlsafe_b64encode(hashlib.sha256(settings.jwt_secret_key.encode("utf-8")).digest())
    return Fernet(derived)


def encrypt_mfa_secret(secret: str, settings: Settings) -> str:
    return _build_fernet(settings).encrypt(secret.encode("utf-8")).decode("utf-8")


def decrypt_mfa_secret(ciphertext: str, settings: Settings) -> str:
    try:
        return _build_fernet(settings).decrypt(ciphertext.encode("utf-8")).decode("utf-8")
    except InvalidToken as exc:
        raise AuthenticationError("Unable to decrypt MFA secret", error_code="mfa_error") from exc


def generate_totp_secret() -> str:
    return pyotp.random_base32()


def build_totp_provisioning_uri(secret: str, *, account_name: str, issuer_name: str) -> str:
    return pyotp.TOTP(secret).provisioning_uri(name=account_name, issuer_name=issuer_name)


def verify_totp_code(secret: str, code: str, *, valid_window: int = 1) -> bool:
    cleaned = str(code or "").strip().replace(" ", "")
    if not cleaned.isdigit() or len(cleaned) != 6:
        return False
    return bool(pyotp.TOTP(secret).verify(cleaned, valid_window=valid_window))


def generate_recovery_codes(count: int = 8) -> tuple[list[str], list[str]]:
    """Generate one-time plaintext recovery codes and their SHA-256 hashes."""
    plain_codes: list[str] = []
    hashed_codes: list[str] = []
    for _ in range(count):
        raw = f"{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}"
        plain_codes.append(raw)
        hashed_codes.append(hash_opaque_token(raw))
    return plain_codes, hashed_codes
