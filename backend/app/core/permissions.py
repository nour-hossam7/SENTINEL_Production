"""Server-side Role-Based Access Control (RBAC) definitions and FastAPI dependencies.

Enforces deny-by-default authorization across four baseline roles:
- Admin
- Operator
- Reviewer
- Viewer
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Optional

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from ..models.auth import Role, User
from .config import Settings
from .exceptions import AuthenticationError, AuthorizationError
from .security import decode_jwt_token


class Permissions:
    USERS_READ = "users:read"
    USERS_WRITE = "users:write"
    ROLES_READ = "roles:read"
    ROLES_WRITE = "roles:write"
    CAMERAS_READ = "cameras:read"
    CAMERAS_WRITE = "cameras:write"
    OBSERVATIONS_READ = "observations:read"
    OBSERVATIONS_WRITE = "observations:write"
    TRACKS_READ = "tracks:read"
    EVENTS_READ = "events:read"
    EVENTS_WRITE = "events:write"
    EVENTS_REVIEW = "events:review"
    EVENTS_EXPORT = "events:export"
    CASES_READ = "cases:read"
    CASES_WRITE = "cases:write"
    EVIDENCE_READ = "evidence:read"
    EVIDENCE_WRITE = "evidence:write"
    EVIDENCE_EXPORT = "evidence:export"
    AUDIT_READ = "audit:read"
    VMS_READ = "vms:read"
    SYSTEM_MANAGE = "system:manage"


ALL_PERMISSIONS: dict[str, str] = {
    Permissions.USERS_READ: "View user accounts",
    Permissions.USERS_WRITE: "Create, modify, deactivate, or delete user accounts",
    Permissions.ROLES_READ: "View roles and permission assignments",
    Permissions.ROLES_WRITE: "Create/update roles and assign roles to users",
    Permissions.CAMERAS_READ: "View cameras and camera health snapshots",
    Permissions.CAMERAS_WRITE: "Register and modify camera configurations",
    Permissions.OBSERVATIONS_READ: "Query persisted tracking observations",
    Permissions.OBSERVATIONS_WRITE: "Ingest tracking observations from Person 1/2 adapters",
    Permissions.TRACKS_READ: "Query camera-scoped track segments",
    Permissions.EVENTS_READ: "View surveillance events and event timelines",
    Permissions.EVENTS_WRITE: "Ingest events from Person 2 rule engine adapters",
    Permissions.EVENTS_REVIEW: "Submit human review decisions (confirm, reject, uncertain)",
    Permissions.EVENTS_EXPORT: "Export authorized event metadata packages (excluding appearance features)",
    Permissions.CASES_READ: "View permitted investigation and review cases",
    Permissions.CASES_WRITE: "Create/update permitted cases and link events",
    Permissions.EVIDENCE_READ: "Access authorized evidence metadata",
    Permissions.EVIDENCE_WRITE: "Register evidence metadata records",
    Permissions.EVIDENCE_EXPORT: "Export authorized evidence reference packages",
    Permissions.AUDIT_READ: "Read append-only security and administrative audit logs",
    Permissions.VMS_READ: "Query VMS adapter connection status and metadata",
    Permissions.SYSTEM_MANAGE: "Manage system-level configuration and outbox workers",
}


DEFAULT_ROLE_PERMISSIONS: dict[str, tuple[str, list[str]]] = {
    "Admin": (
        "Full system administration, user/role management, cameras, events, cases, evidence, exports, and audit logs",
        sorted(ALL_PERMISSIONS.keys()),
    ),
    "Operator": (
        "Monitor cameras, ingest/observe live events and observations, open cases, inspect VMS health",
        [
            Permissions.CAMERAS_READ,
            Permissions.OBSERVATIONS_READ,
            Permissions.OBSERVATIONS_WRITE,
            Permissions.TRACKS_READ,
            Permissions.EVENTS_READ,
            Permissions.EVENTS_WRITE,
            Permissions.CASES_READ,
            Permissions.CASES_WRITE,
            Permissions.EVIDENCE_WRITE,
            Permissions.VMS_READ,
        ],
    ),
    "Reviewer": (
        "Review surveillance events (confirm, reject, uncertain), manage review cases, and access authorized evidence",
        [
            Permissions.CAMERAS_READ,
            Permissions.TRACKS_READ,
            Permissions.EVENTS_READ,
            Permissions.EVENTS_REVIEW,
            Permissions.CASES_READ,
            Permissions.CASES_WRITE,
            Permissions.EVIDENCE_READ,
        ],
    ),
    "Exporter": (
        "Export authorized event and evidence metadata packages (Technical Plan governance role; read-only review)",
        [
            Permissions.CAMERAS_READ,
            Permissions.TRACKS_READ,
            Permissions.EVENTS_READ,
            Permissions.EVENTS_EXPORT,
            Permissions.CASES_READ,
            Permissions.EVIDENCE_READ,
            Permissions.EVIDENCE_EXPORT,
        ],
    ),
    "Viewer": (
        "Read-only access to explicitly permitted camera, track, case, and event summaries",
        [
            Permissions.CAMERAS_READ,
            Permissions.TRACKS_READ,
            Permissions.EVENTS_READ,
            Permissions.CASES_READ,
        ],
    ),
}

_bearer_scheme = HTTPBearer(auto_error=False)


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db_session(request: Request):
    yield from request.app.state.db_manager.get_session()


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> User:
    """Validate Bearer JWT access token and return the active User record."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise AuthenticationError("Authentication credentials were not provided", error_code="missing_token")

    payload = decode_jwt_token(credentials.credentials, settings, expected_type="access")
    try:
        user_id = int(payload["sub"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AuthenticationError("Malformed token subject", error_code="invalid_token") from exc

    stmt = (
        select(User)
        .options(selectinload(User.roles).selectinload(Role.permissions))
        .where(User.id == user_id)
    )
    user = db.execute(stmt).scalar_one_or_none()
    if user is None:
        raise AuthenticationError("Authenticated user no longer exists", error_code="user_not_found")
    if not user.is_active:
        raise AuthenticationError("User account is inactive", error_code="inactive_account")
    return user


def require_permissions(*required_permissions: str) -> Callable[..., User]:
    """FastAPI dependency enforcing deny-by-default RBAC permissions on the server."""
    required = set(required_permissions)

    def _dependency(current_user: User = Depends(get_current_user)) -> User:
        if not required:
            return current_user
        granted = current_user.permission_names
        missing = sorted(required - granted)
        if missing:
            raise AuthorizationError(
                "Insufficient permissions to perform this action",
                details={"missing_permissions": missing},
            )
        return current_user

    return _dependency


def permitted_sites_for_user(user: User) -> Optional[list[str]]:
    """Return allowed site IDs for a user, or None when unrestricted (Admin / unset scope)."""
    if Permissions.SYSTEM_MANAGE in user.permission_names:
        return None
    if user.allowed_sites is None:
        return None
    return [str(s).strip() for s in user.allowed_sites if str(s).strip()]


def enforce_site_access(user: User, site_id: Optional[str]) -> None:
    """Enforce server-side site-level authorization when the user has an explicit site scope."""
    allowed = permitted_sites_for_user(user)
    if allowed is None:
        return
    target = str(site_id or "default").strip()
    if target not in allowed:
        raise AuthorizationError(
            "Access denied for requested site",
            error_code="site_access_denied",
            details={"requested_site_id": target},
        )
