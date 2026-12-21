"""Safe local development RBAC seeding and optional bootstrap Admin CLI.

Usage:
    # Seed baseline roles (Admin, Operator, Reviewer, Exporter, Viewer) & permissions:
    .venv/bin/python -m backend.app.db.bootstrap_dev

    # Optionally create an initial local dev Admin account via env vars (never hardcoded):
    SENTINEL_BOOTSTRAP_ADMIN_USERNAME=dev_admin \\
    SENTINEL_BOOTSTRAP_ADMIN_EMAIL=dev_admin@sentinel.example.com \\
    SENTINEL_BOOTSTRAP_ADMIN_PASSWORD='StrongDevPassword123!' \\
    .venv/bin/python -m backend.app.db.bootstrap_dev

Refuses to bootstrap a dev admin when SENTINEL_ENV=production.
"""
from __future__ import annotations

import os
import sys

from ..core.config import get_settings
from ..core.security import hash_password, validate_password_policy
from ..models.auth import User
from ..repositories.users import RoleRepository, UserRepository
from .seed import seed_rbac_defaults
from .session import DatabaseManager


def main() -> int:
    settings = get_settings()
    db_manager = DatabaseManager(settings)
    try:
        with db_manager.session_factory() as db:
            roles = seed_rbac_defaults(db)
            print(f"Seeded {len(roles)} RBAC roles: {', '.join(sorted(roles.keys()))}")

            username = os.getenv("SENTINEL_BOOTSTRAP_ADMIN_USERNAME", "").strip()
            email = os.getenv("SENTINEL_BOOTSTRAP_ADMIN_EMAIL", "").strip().lower()
            password = os.getenv("SENTINEL_BOOTSTRAP_ADMIN_PASSWORD", "")

            if username or email or password:
                if settings.env == "production":
                    print("ERROR: Dev admin bootstrap is disabled when SENTINEL_ENV=production.", file=sys.stderr)
                    return 2
                if not (username and email and password):
                    print(
                        "ERROR: Set all three of SENTINEL_BOOTSTRAP_ADMIN_USERNAME, "
                        "SENTINEL_BOOTSTRAP_ADMIN_EMAIL, and SENTINEL_BOOTSTRAP_ADMIN_PASSWORD.",
                        file=sys.stderr,
                    )
                    return 2

                validate_password_policy(password)
                users_repo = UserRepository(db)
                if users_repo.get_by_username(username) is not None:
                    print(f"Bootstrap user '{username}' already exists; skipping creation.")
                    return 0

                admin_role = RoleRepository(db).get_by_name("Admin")
                user = User(
                    username=username,
                    email=email,
                    password_hash=hash_password(password),
                    full_name="Development Administrator",
                    is_active=True,
                    is_verified=True,
                    roles=[admin_role] if admin_role is not None else [],
                )
                users_repo.add(user)
                db.commit()
                print(f"Created development Admin account '{username}'.")
        return 0
    finally:
        db_manager.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
