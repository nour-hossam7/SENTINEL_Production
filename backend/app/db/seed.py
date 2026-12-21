"""Idempotent RBAC role and permission seeding."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..core.permissions import ALL_PERMISSIONS, DEFAULT_ROLE_PERMISSIONS
from ..models.auth import Permission, Role


def seed_rbac_defaults(db: Session) -> dict[str, Role]:
    """Ensure baseline permissions and the 4 core roles exist without duplicating rows."""
    existing_perms = {
        perm.name: perm
        for perm in db.execute(select(Permission)).scalars().all()
    }
    for perm_name, desc in ALL_PERMISSIONS.items():
        if perm_name not in existing_perms:
            perm = Permission(name=perm_name, description=desc)
            db.add(perm)
            existing_perms[perm_name] = perm
    db.flush()

    existing_roles = {
        role.name: role
        for role in db.execute(select(Role)).scalars().all()
    }
    for role_name, (desc, perm_names) in DEFAULT_ROLE_PERMISSIONS.items():
        role = existing_roles.get(role_name)
        if role is None:
            role = Role(name=role_name, description=desc, is_system=True)
            role.permissions = [existing_perms[p] for p in perm_names]
            db.add(role)
            existing_roles[role_name] = role
        else:
            current = {p.name for p in role.permissions}
            for p_name in perm_names:
                if p_name not in current:
                    role.permissions.append(existing_perms[p_name])
    db.commit()
    return existing_roles
