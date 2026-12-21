"""Role and permission management endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from ....core.exceptions import ConflictError, DomainValidationError, NotFoundError
from ....core.permissions import Permissions, get_db_session, require_permissions
from ....models.auth import Role, User
from ....repositories.users import RoleRepository
from ....schemas.users import PermissionRead, RoleCreate, RoleRead, RoleUpdate
from ....services.audit_service import AuditService

router = APIRouter(tags=["Roles & Permissions"])


def _to_role_read(role: Role) -> RoleRead:
    return RoleRead(
        id=role.id,
        name=role.name,
        description=role.description,
        is_system=role.is_system,
        permissions=sorted(p.name for p in role.permissions),
    )


@router.get("/roles", response_model=list[RoleRead])
def list_roles(
    _actor: User = Depends(require_permissions(Permissions.ROLES_READ)),
    db: Session = Depends(get_db_session),
) -> list[RoleRead]:
    return [_to_role_read(r) for r in RoleRepository(db).list_roles()]


@router.post("/roles", response_model=RoleRead, status_code=status.HTTP_201_CREATED)
def create_role(
    payload: RoleCreate,
    actor: User = Depends(require_permissions(Permissions.ROLES_WRITE)),
    db: Session = Depends(get_db_session),
) -> RoleRead:
    repo = RoleRepository(db)
    audit = AuditService(db)
    if repo.get_by_name(payload.name) is not None:
        raise ConflictError(f"Role '{payload.name}' already exists")

    requested_perms = list(dict.fromkeys(payload.permission_names))
    perms = repo.get_permissions_by_names(requested_perms)
    if len(perms) != len(requested_perms):
        missing = sorted(set(requested_perms) - {p.name for p in perms})
        raise DomainValidationError("Unknown permission(s)", details={"missing_permissions": missing})

    role = Role(name=payload.name, description=payload.description, is_system=False, permissions=perms)
    repo.add(role)
    audit.record(
        action="role.create",
        resource_type="role",
        resource_id=str(role.id),
        result="success",
        actor=actor,
        metadata={"name": role.name, "permissions": sorted(requested_perms)},
    )
    db.commit()
    return _to_role_read(repo.get_by_id(role.id) or role)


@router.patch("/roles/{role_id}", response_model=RoleRead)
def update_role(
    role_id: int,
    payload: RoleUpdate,
    actor: User = Depends(require_permissions(Permissions.ROLES_WRITE)),
    db: Session = Depends(get_db_session),
) -> RoleRead:
    repo = RoleRepository(db)
    audit = AuditService(db)
    role = repo.get_by_id(role_id)
    if role is None:
        raise NotFoundError(f"Role {role_id} not found")

    if payload.description is not None:
        role.description = payload.description
    if payload.permission_names is not None:
        requested_perms = list(dict.fromkeys(payload.permission_names))
        perms = repo.get_permissions_by_names(requested_perms)
        if len(perms) != len(requested_perms):
            missing = sorted(set(requested_perms) - {p.name for p in perms})
            raise DomainValidationError("Unknown permission(s)", details={"missing_permissions": missing})
        role.permissions = perms

    audit.record(
        action="role.update",
        resource_type="role",
        resource_id=str(role.id),
        result="success",
        actor=actor,
        metadata={"name": role.name, "permissions": sorted(p.name for p in role.permissions)},
    )
    db.commit()
    return _to_role_read(repo.get_by_id(role.id) or role)


@router.get("/permissions", response_model=list[PermissionRead])
def list_permissions(
    _actor: User = Depends(require_permissions(Permissions.ROLES_READ)),
    db: Session = Depends(get_db_session),
) -> list[PermissionRead]:
    return [PermissionRead.model_validate(p) for p in RoleRepository(db).list_permissions()]
