"""Repositories for Users, Roles, Permissions, RefreshTokenSessions, and PasswordResetTokens."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from ..models.auth import PasswordResetToken, Permission, RefreshTokenSession, Role, User


class UserRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, user_id: int) -> Optional[User]:
        stmt = (
            select(User)
            .options(selectinload(User.roles).selectinload(Role.permissions))
            .where(User.id == user_id)
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_username(self, username: str) -> Optional[User]:
        stmt = (
            select(User)
            .options(selectinload(User.roles).selectinload(Role.permissions))
            .where(User.username == username)
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_email(self, email: str) -> Optional[User]:
        stmt = (
            select(User)
            .options(selectinload(User.roles).selectinload(Role.permissions))
            .where(User.email == email.lower())
        )
        return self.db.execute(stmt).scalar_one_or_none()

    def list_users(self, *, limit: int = 50, offset: int = 0) -> tuple[list[User], int]:
        total = int(self.db.execute(select(func.count(User.id))).scalar_one())
        stmt = (
            select(User)
            .options(selectinload(User.roles).selectinload(Role.permissions))
            .order_by(User.id.asc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.db.execute(stmt).scalars().all()), total

    def add(self, user: User) -> User:
        self.db.add(user)
        self.db.flush()
        return user

    def delete(self, user: User) -> None:
        self.db.delete(user)
        self.db.flush()


class RoleRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, role_id: int) -> Optional[Role]:
        stmt = select(Role).options(selectinload(Role.permissions)).where(Role.id == role_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_name(self, name: str) -> Optional[Role]:
        stmt = select(Role).options(selectinload(Role.permissions)).where(Role.name == name)
        return self.db.execute(stmt).scalar_one_or_none()

    def get_by_names(self, names: list[str]) -> list[Role]:
        if not names:
            return []
        stmt = select(Role).options(selectinload(Role.permissions)).where(Role.name.in_(names))
        return list(self.db.execute(stmt).scalars().all())

    def list_roles(self) -> list[Role]:
        stmt = select(Role).options(selectinload(Role.permissions)).order_by(Role.id.asc())
        return list(self.db.execute(stmt).scalars().all())

    def list_permissions(self) -> list[Permission]:
        return list(self.db.execute(select(Permission).order_by(Permission.name.asc())).scalars().all())

    def get_permissions_by_names(self, names: list[str]) -> list[Permission]:
        if not names:
            return []
        return list(self.db.execute(select(Permission).where(Permission.name.in_(names))).scalars().all())

    def add(self, role: Role) -> Role:
        self.db.add(role)
        self.db.flush()
        return role


class SessionRepository:
    def __init__(self, db: Session):
        self.db = db

    def create_refresh_session(self, session_obj: RefreshTokenSession) -> RefreshTokenSession:
        self.db.add(session_obj)
        self.db.flush()
        return session_obj

    def get_by_jti(self, jti: str) -> Optional[RefreshTokenSession]:
        return self.db.execute(
            select(RefreshTokenSession).where(RefreshTokenSession.token_jti == jti)
        ).scalar_one_or_none()

    def get_by_hash(self, token_hash: str) -> Optional[RefreshTokenSession]:
        return self.db.execute(
            select(RefreshTokenSession).where(RefreshTokenSession.token_hash == token_hash)
        ).scalar_one_or_none()

    def revoke_family(self, family_id: str, revoked_at: datetime) -> int:
        rows = list(
            self.db.execute(
                select(RefreshTokenSession).where(
                    RefreshTokenSession.token_family_id == family_id,
                    RefreshTokenSession.is_revoked.is_(False),
                )
            ).scalars().all()
        )
        for row in rows:
            row.is_revoked = True
            row.revoked_at = revoked_at
        self.db.flush()
        return len(rows)

    def revoke_all_for_user(self, user_id: int, revoked_at: datetime) -> int:
        rows = list(
            self.db.execute(
                select(RefreshTokenSession).where(
                    RefreshTokenSession.user_id == user_id,
                    RefreshTokenSession.is_revoked.is_(False),
                )
            ).scalars().all()
        )
        for row in rows:
            row.is_revoked = True
            row.revoked_at = revoked_at
        self.db.flush()
        return len(rows)

    def create_reset_token(self, reset_obj: PasswordResetToken) -> PasswordResetToken:
        self.db.add(reset_obj)
        self.db.flush()
        return reset_obj

    def get_reset_token_by_hash(self, token_hash: str) -> Optional[PasswordResetToken]:
        return self.db.execute(
            select(PasswordResetToken).where(PasswordResetToken.token_hash == token_hash)
        ).scalar_one_or_none()
