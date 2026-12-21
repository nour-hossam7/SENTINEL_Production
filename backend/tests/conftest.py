"""Shared pytest fixtures for Person 3 backend tests using Alembic-migrated isolated SQLite DBs."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from alembic import command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
import pytest

from backend.app.core.config import Settings
from backend.app.core.security import hash_password
from backend.app.db.seed import seed_rbac_defaults
from backend.app.db.session import DatabaseManager
from backend.app.integrations.vms import MockVMSAdapter
from backend.app.main import create_app
from backend.app.models.auth import User
from backend.app.repositories.users import RoleRepository


REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "backend" / "alembic.ini"


def run_alembic_upgrade(database_url: str, revision: str = "head") -> None:
    cfg = AlembicConfig(str(ALEMBIC_INI))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "app" / "db" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.upgrade(cfg, revision)


def run_alembic_downgrade(database_url: str, revision: str = "base") -> None:
    cfg = AlembicConfig(str(ALEMBIC_INI))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "app" / "db" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    command.downgrade(cfg, revision)


@pytest.fixture()
def backend_env(tmp_path: Path):
    """Provision an isolated Alembic-migrated database, evidence root, and FastAPI app."""
    db_path = tmp_path / "sentinel_test.sqlite3"
    db_url = f"sqlite:///{db_path}"
    evidence_root = tmp_path / "evidence_root"
    evidence_root.mkdir(parents=True, exist_ok=True)
    bridge_status_path = tmp_path / "bridge_status.json"
    bridge_events_db = tmp_path / "events.sqlite3"

    run_alembic_upgrade(db_url, "head")

    settings = Settings(
        env="test",
        database_url=db_url,
        jwt_secret_key="test-only-ephemeral-secret-key-at-least-32-chars-0123456789",
        access_token_expire_minutes=15,
        refresh_token_expire_days=7,
        max_login_failures=3,
        login_lockout_minutes=10,
        vms_adapter="mock",
        bridge_status_path=str(bridge_status_path),
        bridge_events_db_path=str(bridge_events_db),
        evidence_storage_root=str(evidence_root),
        outbox_max_attempts=3,
        outbox_base_backoff_seconds=2.0,
    )
    db_manager = DatabaseManager(settings)
    vms_adapter = MockVMSAdapter()

    with db_manager.session_factory() as db:
        seed_rbac_defaults(db)
        roles_repo = RoleRepository(db)
        seeded_users = [
            ("admin_user", "admin@sentinel.local", "AdminPass123!", "Admin"),
            ("operator_user", "operator@sentinel.local", "OperatorPass123!", "Operator"),
            ("reviewer_user", "reviewer@sentinel.local", "ReviewerPass123!", "Reviewer"),
            ("exporter_user", "exporter@sentinel.local", "ExporterPass123!", "Exporter"),
            ("viewer_user", "viewer@sentinel.local", "ViewerPass123!", "Viewer"),
        ]
        for username, email, pwd, role_name in seeded_users:
            role = roles_repo.get_by_name(role_name)
            assert role is not None
            db.add(
                User(
                    username=username,
                    email=email,
                    password_hash=hash_password(pwd),
                    full_name=f"Test {role_name}",
                    is_active=True,
                    is_verified=True,
                    roles=[role],
                )
            )
        db.commit()

    app = create_app(settings=settings, db_manager=db_manager, vms_adapter=vms_adapter)
    with TestClient(app) as client:
        yield {
            "client": client,
            "app": app,
            "settings": settings,
            "db_manager": db_manager,
            "vms_adapter": vms_adapter,
            "db_url": db_url,
            "evidence_root": evidence_root,
            "bridge_status_path": bridge_status_path,
            "bridge_events_db": bridge_events_db,
        }
    db_manager.dispose()


@pytest.fixture()
def auth_headers_factory(backend_env) -> Callable[[str, str], dict[str, str]]:
    client: TestClient = backend_env["client"]

    def _login(username: str, password: str, totp_code: str | None = None) -> dict[str, str]:
        body = {"username": username, "password": password}
        if totp_code is not None:
            body["totp_code"] = totp_code
        resp = client.post("/api/v1/auth/login", json=body)
        assert resp.status_code == 200, resp.text
        token = resp.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    return _login
