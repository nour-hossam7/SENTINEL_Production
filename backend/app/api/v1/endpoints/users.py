"""User management and role assignment endpoints (Admin RBAC protected)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from ....core.exceptions import ConflictError, DomainValidationError, NotFoundError
from ....core.permissions import Permissions, get_db_session, require_permissions
from ....core.security import hash_password, validate_password_policy
from ....models.auth import User
from ....repositories.users import RoleRepository, UserRepository
from ....schemas.common import MessageResponse, PaginatedResponse
from ....schemas.users import UserCreate, UserRead, UserRoleAssignRequest, UserUpdate
from ....services.audit_service import AuditService

router = APIRouter(prefix="/users", tags=["Users"])


def _to_user_read(user: User) -> UserRead:
    return UserRead(
        id=user.id,
        username=user.username,
        email=user.email,
        full_name=user.full_name,
        is_active=user.is_active,
        is_verified=user.is_verified,
        mfa_enabled=user.mfa_enabled,
        roles=user.role_names,
        allowed_sites=list(user.allowed_sites) if user.allowed_sites is not None else None,
        created_at=user.created_at,
        updated_at=user.updated_at,
        last_login_at=user.last_login_at,
    )


@router.get("", response_model=PaginatedResponse[UserRead])
def list_users(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _actor: User = Depends(require_permissions(Permissions.USERS_READ)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[UserRead]:
    users, total = UserRepository(db).list_users(limit=limit, offset=offset)
    return PaginatedResponse(items=[_to_user_read(u) for u in users], total=total, limit=limit, offset=offset)


@router.get("/{user_id}", response_model=UserRead)
def get_user(
    user_id: int,
    _actor: User = Depends(require_permissions(Permissions.USERS_READ)),
    db: Session = Depends(get_db_session),
) -> UserRead:
    user = UserRepository(db).get_by_id(user_id)
    if user is None:
        raise NotFoundError(f"User {user_id} not found")
    return _to_user_read(user)


@router.post("", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserCreate,
    actor: User = Depends(require_permissions(Permissions.USERS_WRITE)),
    db: Session = Depends(get_db_session),
) -> UserRead:
    users_repo = UserRepository(db)
    roles_repo = RoleRepository(db)
    audit = AuditService(db)

    validate_password_policy(payload.password)
    clean_username = payload.username.strip()
    clean_email = payload.email.strip().lower()
    if users_repo.get_by_username(clean_username) is not None:
        raise ConflictError("Username already exists")
    if users_repo.get_by_email(clean_email) is not None:
        raise ConflictError("Email already exists")

    requested_roles = list(dict.fromkeys(payload.role_names or ["Viewer"]))
    roles = roles_repo.get_by_names(requested_roles)
    if len(roles) != len(requested_roles):
        found = {r.name for r in roles}
        missing = sorted(set(requested_roles) - found)
        raise DomainValidationError("Unknown role(s)", details={"missing_roles": missing})

    clean_sites = (
        [s.strip() for s in payload.allowed_sites if s.strip()]
        if payload.allowed_sites is not None
        else None
    )
    user = User(
        username=clean_username,
        email=clean_email,
        password_hash=hash_password(payload.password),
        full_name=payload.full_name,
        is_active=payload.is_active,
        is_verified=payload.is_verified,
        allowed_sites=clean_sites,
        roles=roles,
    )
    users_repo.add(user)
    audit.record(
        action="user.create",
        resource_type="user",
        resource_id=str(user.id),
        result="success",
        actor=actor,
        metadata={"username": user.username, "roles": user.role_names, "allowed_sites": clean_sites},
    )
    db.commit()
    return _to_user_read(users_repo.get_by_id(user.id) or user)


@router.patch("/{user_id}", response_model=UserRead)
def update_user(
    user_id: int,
    payload: UserUpdate,
    actor: User = Depends(require_permissions(Permissions.USERS_WRITE)),
    db: Session = Depends(get_db_session),
) -> UserRead:
    users_repo = UserRepository(db)
    audit = AuditService(db)
    user = users_repo.get_by_id(user_id)
    if user is None:
        raise NotFoundError(f"User {user_id} not found")

    changed: list[str] = []
    if payload.email is not None:
        new_email = payload.email.strip().lower()
        existing = users_repo.get_by_email(new_email)
        if existing is not None and existing.id != user.id:
            raise ConflictError("Email address already in use")
        user.email = new_email
        changed.append("email")
    if payload.full_name is not None:
        user.full_name = payload.full_name
        changed.append("full_name")
    if payload.is_active is not None:
        if user.id == actor.id and payload.is_active is False:
            raise DomainValidationError("Administrators cannot deactivate their own active account")
        user.is_active = payload.is_active
        changed.append("is_active")
    if payload.is_verified is not None:
        user.is_verified = payload.is_verified
        changed.append("is_verified")
    if payload.allowed_sites is not None:
        user.allowed_sites = [s.strip() for s in payload.allowed_sites if s.strip()]
        changed.append("allowed_sites")

    audit.record(
        action="user.update",
        resource_type="user",
        resource_id=str(user.id),
        result="success",
        actor=actor,
        metadata={"changed_fields": changed},
    )
    db.commit()
    return _to_user_read(users_repo.get_by_id(user.id) or user)


@router.delete("/{user_id}", response_model=MessageResponse)
def delete_user(
    user_id: int,
    actor: User = Depends(require_permissions(Permissions.USERS_WRITE)),
    db: Session = Depends(get_db_session),
) -> MessageResponse:
    users_repo = UserRepository(db)
    audit = AuditService(db)
    user = users_repo.get_by_id(user_id)
    if user is None:
        raise NotFoundError(f"User {user_id} not found")
    if user.id == actor.id:
        raise DomainValidationError("Administrators cannot delete their own account")

    deleted_username = user.username
    users_repo.delete(user)
    audit.record(
        action="user.delete",
        resource_type="user",
        resource_id=str(user_id),
        result="success",
        actor=actor,
        metadata={"deleted_username": deleted_username},
    )
    db.commit()
    return MessageResponse(message="User deleted", details={"user_id": user_id})


@router.put("/{user_id}/roles", response_model=UserRead)
def assign_user_roles(
    user_id: int,
    payload: UserRoleAssignRequest,
    actor: User = Depends(require_permissions(Permissions.ROLES_WRITE)),
    db: Session = Depends(get_db_session),
) -> UserRead:
    users_repo = UserRepository(db)
    roles_repo = RoleRepository(db)
    audit = AuditService(db)

    user = users_repo.get_by_id(user_id)
    if user is None:
        raise NotFoundError(f"User {user_id} not found")

    requested = list(dict.fromkeys(payload.role_names))
    roles = roles_repo.get_by_names(requested)
    if len(roles) != len(requested):
        missing = sorted(set(requested) - {r.name for r in roles})
        raise DomainValidationError("Unknown role(s)", details={"missing_roles": missing})

    previous_roles = user.role_names
    user.roles = roles
    audit.record(
        action="role.assign",
        resource_type="user",
        resource_id=str(user.id),
        result="success",
        actor=actor,
        metadata={"previous_roles": previous_roles, "new_roles": sorted(requested)},
    )
    db.commit()
    return _to_user_read(users_repo.get_by_id(user.id) or user)
