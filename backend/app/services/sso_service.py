"""Provider-independent OpenID Connect (OIDC) SSO integration architecture.

Does NOT claim an external Identity Provider is connected unless real issuer,
client_id, client_secret, and redirect_uri are supplied and verified.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import secrets
from typing import Any, Optional
from urllib.parse import urlencode

from ..core.config import Settings
from ..core.exceptions import DomainValidationError, ServiceUnavailableError


@dataclass(frozen=True)
class OIDCAuthorizationRequest:
    authorization_url: str
    state: str
    code_verifier: str
    code_challenge: str
    code_challenge_method: str = "S256"
    provider_name: str = "oidc"


@dataclass(frozen=True)
class OIDCVerifiedIdentity:
    provider: str
    subject: str
    email: str
    username: str
    full_name: Optional[str] = None
    email_verified: bool = False


class OIDCProviderAdapter:
    """Provider-independent OIDC SSO adapter with PKCE S256 support."""

    def __init__(self, settings: Settings):
        self.settings = settings

    def missing_requirements(self) -> list[str]:
        missing: list[str] = []
        if not self.settings.oidc_enabled:
            missing.append("SENTINEL_OIDC_ENABLED=true")
        if not (self.settings.oidc_issuer_url or "").strip():
            missing.append("SENTINEL_OIDC_ISSUER_URL")
        if not (self.settings.oidc_client_id or "").strip():
            missing.append("SENTINEL_OIDC_CLIENT_ID")
        if not (self.settings.oidc_client_secret or "").strip():
            missing.append("SENTINEL_OIDC_CLIENT_SECRET")
        if not (self.settings.oidc_redirect_uri or "").strip():
            missing.append("SENTINEL_OIDC_REDIRECT_URI")
        return missing

    @property
    def is_configured(self) -> bool:
        return len(self.missing_requirements()) == 0

    def status_summary(self) -> dict[str, Any]:
        missing = self.missing_requirements()
        configured = len(missing) == 0
        return {
            "enabled": bool(self.settings.oidc_enabled),
            "configured": configured,
            "provider_name": self.settings.oidc_provider_name,
            "issuer_url": self.settings.oidc_issuer_url if configured else None,
            "status": "configured_pending_idp_verification" if configured else "deferred_unconfigured",
            "missing_requirements": missing,
        }

    def build_authorization_request(
        self,
        *,
        authorization_endpoint: Optional[str] = None,
        state: Optional[str] = None,
    ) -> OIDCAuthorizationRequest:
        """Build an OIDC Authorization Code + PKCE (S256) request URL."""
        if not self.is_configured:
            raise ServiceUnavailableError(
                "OIDC SSO is not configured; external Identity Provider credentials are required",
                details={"missing_requirements": self.missing_requirements()},
            )
        endpoint = authorization_endpoint or f"{str(self.settings.oidc_issuer_url).rstrip('/')}/authorize"
        req_state = state or secrets.token_urlsafe(24)
        code_verifier = secrets.token_urlsafe(48)
        digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
        code_challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")

        params = {
            "response_type": "code",
            "client_id": self.settings.oidc_client_id,
            "redirect_uri": self.settings.oidc_redirect_uri,
            "scope": self.settings.oidc_scopes,
            "state": req_state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return OIDCAuthorizationRequest(
            authorization_url=f"{endpoint}?{urlencode(params)}",
            state=req_state,
            code_verifier=code_verifier,
            code_challenge=code_challenge,
            provider_name=self.settings.oidc_provider_name,
        )

    def map_verified_claims(self, claims: dict[str, Any]) -> OIDCVerifiedIdentity:
        """Map verified OIDC ID-token claims into a normalized identity record.

        Callers must verify the token signature, issuer, audience, and nonce against
        the provider's JWKS before passing claims into this mapper.
        """
        subject = str(claims.get("sub") or "").strip()
        email = str(claims.get("email") or "").strip().lower()
        if not subject or not email:
            raise DomainValidationError("OIDC claims must include non-empty 'sub' and 'email'")
        preferred_username = str(claims.get("preferred_username") or email.split("@")[0]).strip()
        return OIDCVerifiedIdentity(
            provider=self.settings.oidc_provider_name,
            subject=subject,
            email=email,
            username=preferred_username[:64],
            full_name=(str(claims["name"]).strip()[:150] if claims.get("name") else None),
            email_verified=bool(claims.get("email_verified", False)),
        )
