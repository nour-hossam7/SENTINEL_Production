"""Tests for append-only AuditLog, sensitive-data scrubbing, and Transactional Outbox delivery."""
from __future__ import annotations

from datetime import timedelta

import pytest

from backend.app.core.logging import sanitize_value
from backend.app.core.security import utcnow
from backend.app.models.reliability import AuditLog, AuditLogImmutabilityError, OutboxEvent
from backend.app.services.audit_service import AuditService
from backend.app.services.outbox_service import OutboxProcessor
from backend.app.workers.outbox_worker import OutboxWorker


def test_audit_logs_are_append_only_and_scrub_sensitive_data(backend_env, auth_headers_factory):
    client = backend_env["client"]
    db_manager = backend_env["db_manager"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")

    # Trigger login failure + camera creation with accidental RTSP credentials in config
    client.post("/api/v1/auth/login", json={"username": "admin_user", "password": "WrongPassword99!"})
    cam_resp = client.post(
        "/api/v1/cameras",
        headers=admin_h,
        json={
            "camera_id": "CAM_AUDIT_01",
            "name": "Audit Cam",
            "configuration": {
                "note": "stream at rtsp://admin:SuperSecretPass@10.0.0.5:554/live",
                "password": "should-be-stripped",
                "appearance_feature": [0.1, 0.2, 0.3],
            },
        },
    )
    assert cam_resp.status_code == 201
    cfg = cam_resp.json()["configuration"]
    assert "SuperSecretPass" not in str(cfg)
    assert "password" not in cfg
    assert "appearance_feature" not in cfg

    # Direct AuditService scrubbing check
    with db_manager.session_factory() as db:
        entry = AuditService(db).record(
            action="security.test",
            resource_type="test",
            resource_id="1",
            metadata={
                "password": "PlainPassword123!",
                "jwt_secret": "top-secret-jwt",
                "refresh_token": "tok-abc",
                "appearance_feature": [0.5, 0.5],
                "url": "rtsp://user:MyRtspPass@192.168.1.20/stream1",
                "safe_key": "kept",
            },
            commit=True,
        )
        assert entry.metadata_json == {
            "url": "rtsp://[REDACTED]@192.168.1.20/stream1",
            "safe_key": "kept",
        }

        # ORM append-only enforcement: update and delete MUST fail
        entry.action = "tampered.action"
        with pytest.raises(AuditLogImmutabilityError):
            db.flush()
        db.rollback()

    with db_manager.session_factory() as db:
        first_log = db.query(AuditLog).first()
        assert first_log is not None
        db.delete(first_log)
        with pytest.raises(AuditLogImmutabilityError):
            db.flush()
        db.rollback()

    # API exposes GET /audit-logs only (no DELETE or PATCH)
    logs_resp = client.get("/api/v1/audit-logs", headers=admin_h)
    assert logs_resp.status_code == 200
    assert logs_resp.json()["total"] >= 3
    assert client.delete("/api/v1/audit-logs", headers=admin_h).status_code == 405

    assert sanitize_value({"rtsp_url": "rtsp://u:p@h", "ok": 1}) == {"ok": 1}


def test_transactional_outbox_delivery_retries_backoff_dead_letter_and_idempotency(
    backend_env, auth_headers_factory
):
    client = backend_env["client"]
    db_manager = backend_env["db_manager"]
    settings = backend_env["settings"]
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")

    # Ingest 2 events -> creates 2 pending OutboxEvent rows atomically
    ev1 = client.post(
        "/api/v1/events",
        headers=op_h,
        json={
            "event_type": "zone_dwell",
            "rule_id": "outbox_rule",
            "rule_version": "1.0.0",
            "camera_id": "CAM_01",
            "occurrence_bucket": "ob-1",
        },
    ).json()["event"]["event_id"]
    ev2 = client.post(
        "/api/v1/events",
        headers=op_h,
        json={
            "event_type": "zone_dwell",
            "rule_id": "outbox_rule",
            "rule_version": "1.0.0",
            "camera_id": "CAM_01",
            "occurrence_bucket": "ob-2",
        },
    ).json()["event"]["event_id"]

    # Scenario 1: ev1 fails twice then succeeds on attempt 3; ev2 fails all 3 attempts -> dead_letter
    call_counts: dict[str, int] = {}
    delivered_ids: list[str] = []

    def flaky_handler(item: OutboxEvent) -> None:
        call_counts[item.aggregate_id] = call_counts.get(item.aggregate_id, 0) + 1
        if item.aggregate_id == ev2:
            raise ConnectionError("Simulated downstream broker outage")
        if call_counts[item.aggregate_id] < 2:
            raise TimeoutError("Transient timeout")
        delivered_ids.append(item.aggregate_id)

    delivered_ledger: set[str] = set()
    t0 = utcnow()
    with db_manager.session_factory() as db:
        proc = OutboxProcessor(db, settings, handler=flaky_handler, delivered_keys=delivered_ledger)
        # Cycle 1: both fail -> both retried with 2s backoff (base_backoff * 2^0)
        s1 = proc.process_due_batch(now=t0)
        assert s1.fetched == 2
        assert s1.retried == 2
        assert s1.delivered == 0

        # Immediately at t0+0.5s, neither is due yet (backoff respected)
        s_early = proc.process_due_batch(now=t0 + timedelta(seconds=0.5))
        assert s_early.fetched == 0

        # Cycle 2 at t0+3s: ev1 delivers, ev2 fails again (backoff 4s)
        s2 = proc.process_due_batch(now=t0 + timedelta(seconds=3))
        assert s2.delivered == 1
        assert s2.retried == 1
        assert delivered_ids == [ev1]

        # Cycle 3 at t0+10s: ev2 hits max_attempts=3 -> dead_letter
        s3 = proc.process_due_batch(now=t0 + timedelta(seconds=10))
        assert s3.dead_lettered == 1

        row1 = db.query(OutboxEvent).filter_by(aggregate_id=ev1).one()
        row2 = db.query(OutboxEvent).filter_by(aggregate_id=ev2).one()
        assert row1.status == "delivered"
        assert row2.status == "dead_letter"
        assert row2.attempts == 3
        assert "ConnectionError" in (row2.last_error or "")

        # Duplicate processing protection: resetting status to pending while idempotency key is in ledger
        # must NOT invoke handler a second time
        row1.status = "pending"
        db.commit()
        s_dup = proc.process_due_batch(now=t0 + timedelta(seconds=15))
        assert s_dup.skipped_duplicates == 1
        assert delivered_ids == [ev1]

    # OutboxWorker bounded single-cycle runner smoke test
    worker = OutboxWorker(db_manager, settings)
    assert worker.run_forever(max_cycles=1) == 1
