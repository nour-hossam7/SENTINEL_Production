"""Database schema, constraints, rollback, Alembic migration, and PostgreSQL DDL tests."""
from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config as AlembicConfig
import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from backend.app.core.config import Settings
from backend.app.db.session import DatabaseManager
from backend.app.models.surveillance import Camera, EventRecord, TrackSegmentRecord, TrackingObservationRecord
from backend.tests.conftest import ALEMBIC_INI, REPO_ROOT, run_alembic_downgrade, run_alembic_upgrade


def test_alembic_upgrade_downgrade_roundtrip_and_schema_tables(tmp_path: Path):
    db_file = tmp_path / "migration_roundtrip.sqlite3"
    db_url = f"sqlite:///{db_file}"

    run_alembic_upgrade(db_url, "head")
    db_mgr = DatabaseManager(Settings(env="test", database_url=db_url))
    try:
        tables = set(inspect(db_mgr.engine).get_table_names())
        expected = {
            "users",
            "roles",
            "permissions",
            "user_roles",
            "role_permissions",
            "refresh_token_sessions",
            "password_reset_tokens",
            "cameras",
            "cases",
            "case_events",
            "track_segments",
            "tracking_observations",
            "events",
            "evidence",
            "review_records",
            "audit_logs",
            "outbox_events",
            "alembic_version",
        }
        assert expected.issubset(tables)

        # Verify users.allowed_sites column from migration 0002
        user_cols = {c["name"] for c in inspect(db_mgr.engine).get_columns("users")}
        assert "allowed_sites" in user_cols

        # Privacy invariant: tracking_observations must NOT have an appearance_feature column
        obs_cols = {c["name"] for c in inspect(db_mgr.engine).get_columns("tracking_observations")}
        assert "appearance_feature" not in obs_cols
        assert "feature" not in obs_cols
        assert "embedding" not in obs_cols
    finally:
        db_mgr.dispose()

    # Downgrade to base drops all domain tables cleanly
    run_alembic_downgrade(db_url, "base")
    db_mgr2 = DatabaseManager(Settings(env="test", database_url=db_url))
    try:
        remaining = set(inspect(db_mgr2.engine).get_table_names()) - {"alembic_version"}
        assert remaining == set()
    finally:
        db_mgr2.dispose()

    # Re-upgrade to head succeeds cleanly
    run_alembic_upgrade(db_url, "head")


def test_alembic_generates_valid_postgresql_offline_ddl(capsys):
    """Verify Alembic migration produces valid PostgreSQL DDL without requiring a live PG server."""
    cfg = AlembicConfig(str(ALEMBIC_INI))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "app" / "db" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", "postgresql+psycopg://user:pass@localhost:5432/sentinel_db")
    command.upgrade(cfg, "head", sql=True)

    sql_output = capsys.readouterr().out
    assert "CREATE TABLE events" in sql_output
    assert "CREATE TABLE cases" in sql_output
    assert "CREATE TABLE case_events" in sql_output
    assert "ADD COLUMN allowed_sites" in sql_output
    assert "CREATE TABLE audit_logs" in sql_output
    assert "CREATE TABLE outbox_events" in sql_output
    assert "CREATE TABLE tracking_observations" in sql_output
    assert "appearance_feature" not in sql_output


def test_database_uniqueness_fk_check_constraints_and_rollback(backend_env):
    db_manager = backend_env["db_manager"]

    # Uniqueness constraint + rollback leaves DB clean
    with db_manager.session_factory() as db:
        db.add(Camera(camera_id="CAM_UNIQUE", name="Cam 1"))
        db.commit()

    with db_manager.session_factory() as db:
        db.add(Camera(camera_id="CAM_ROLLBACK_TEST", name="Should Roll Back"))
        db.add(Camera(camera_id="CAM_UNIQUE", name="Duplicate"))
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

    with db_manager.session_factory() as db:
        assert db.query(Camera).filter_by(camera_id="CAM_ROLLBACK_TEST").first() is None

    # Foreign key constraint on tracking_observations -> track_segments
    with db_manager.session_factory() as db:
        db.add(
            TrackingObservationRecord(
                camera_id="CAM_UNIQUE",
                frame_id=1,
                frame_timestamp=1.0,
                timestamp_source="host_wall_clock",
                local_track_id=1,
                tracker_epoch=1,
                track_segment_id="NON_EXISTENT_SEGMENT",
                bbox_x1=0.0,
                bbox_y1=0.0,
                bbox_x2=10.0,
                bbox_y2=20.0,
                confidence=0.9,
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

    # Check constraint on EventRecord.review_state
    with db_manager.session_factory() as db:
        db.add(
            EventRecord(
                event_id="evt-bad_check-0123456789abcdef",
                event_type="zone_dwell",
                rule_id="bad_check",
                rule_version="1.0.0",
                camera_id="CAM_UNIQUE",
                review_state="invalid_state",
            )
        )
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()

    # Valid TrackSegment + Observation succeeds
    with db_manager.session_factory() as db:
        db.add(TrackSegmentRecord(segment_id="CAM_UNIQUE:E1:L1", camera_id="CAM_UNIQUE", tracker_epoch=1, local_track_id=1))
        db.flush()
        db.add(
            TrackingObservationRecord(
                camera_id="CAM_UNIQUE",
                frame_id=1,
                frame_timestamp=1.0,
                timestamp_source="host_wall_clock",
                local_track_id=1,
                tracker_epoch=1,
                track_segment_id="CAM_UNIQUE:E1:L1",
                bbox_x1=10.0,
                bbox_y1=20.0,
                bbox_x2=50.0,
                bbox_y2=100.0,
                confidence=0.88,
            )
        )
        db.commit()
