"""Database engine and session lifecycle management.

PostgreSQL is the primary production database. SQLite is supported strictly for
isolated automated tests with foreign-key enforcement enabled.
"""
from __future__ import annotations

from collections.abc import Generator
from typing import Optional

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from ..core.config import Settings, get_settings


def create_db_engine(settings: Settings) -> Engine:
    """Create a SQLAlchemy 2.x Engine configured for PostgreSQL or SQLite testing."""
    url = settings.database_url
    if url.lower().startswith("sqlite"):
        connect_args = {"check_same_thread": False}
        kwargs: dict = {
            "echo": settings.db_echo,
            "future": True,
            "connect_args": connect_args,
        }
        if ":memory:" in url:
            kwargs["poolclass"] = StaticPool
        engine = create_engine(url, **kwargs)

        @event.listens_for(engine, "connect")
        def _enable_sqlite_fks(dbapi_conn, _connection_record) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return engine

    return create_engine(
        url,
        echo=settings.db_echo,
        future=True,
        pool_pre_ping=True,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_timeout=settings.db_pool_timeout,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


class DatabaseManager:
    """Holds engine and sessionmaker bound to an application instance."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.engine = create_db_engine(self.settings)
        self.session_factory = create_session_factory(self.engine)

    def get_session(self) -> Generator[Session, None, None]:
        db = self.session_factory()
        try:
            yield db
        finally:
            db.close()

    def check_health(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def dispose(self) -> None:
        self.engine.dispose()
