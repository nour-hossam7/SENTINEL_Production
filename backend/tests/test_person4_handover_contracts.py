"""Contract and governance tests protecting Technical Plan compliance and Person 4 handover stability."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import time

import pytest
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.models.reliability import OutboxEvent


def test_production_forbids_mock_vms_adapter_silently_activating():
    with pytest.raises(ValidationError, match="prohibited in production"):
        Settings(
            _env_file=None,
            env="production",
            jwt_secret_key="a" * 40,
            vms_adapter="mock",
        )

    # Non-mock adapter passes config validation in production (and reports unconfigured until wired)
    prod = Settings(
        _env_file=None,
        env="production",
        jwt_secret_key="a" * 40,
        vms_adapter="onvif",
    )
    assert prod.vms_adapter == "onvif"


def test_exporter_role_event_export_authorization_and_audit(backend_env, auth_headers_factory):
    client = backend_env["client"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")
    rev_h = auth_headers_factory("reviewer_user", "ReviewerPass123!")
    exp_h = auth_headers_factory("exporter_user", "ExporterPass123!")
    view_h = auth_headers_factory("viewer_user", "ViewerPass123!")

    # Ingest two events on different sites
    for site_id, bucket in (("site_north", "exp-1"), ("site_south", "exp-2")):
        r = client.post(
            "/api/v1/events",
            headers=op_h,
            json={
                "event_type": "zone_dwell",
                "rule_id": "dwell_export",
                "rule_version": "1.0.0",
                "site_id": site_id,
                "camera_id": "CAM_01",
                "occurrence_bucket": bucket,
                "observed_interval": {"start_sec": 1.0, "end_sec": 5.0},
            },
        )
        assert r.status_code == 201

    # Operator, Reviewer, and Viewer cannot export events
    for forbidden_h in (op_h, rev_h, view_h):
        assert client.get("/api/v1/events/export", headers=forbidden_h).status_code == 403

    # Exporter CAN export filtered by site_id, with zero appearance features
    exp_resp = client.get("/api/v1/events/export?site_id=site_north", headers=exp_h)
    assert exp_resp.status_code == 200, exp_resp.text
    data = exp_resp.json()
    assert data["schema_version"] == "1.0"
    assert data["exported_by"] == "exporter_user"
    assert data["count"] == 1
    assert data["events"][0]["site_id"] == "site_north"
    assert data["events"][0]["schema_version"] == "1.0"
    assert "appearance_feature" not in json.dumps(data)

    # Exporter cannot submit reviews or manage users
    ev_id = data["events"][0]["event_id"]
    assert client.post(f"/api/v1/events/{ev_id}/review", headers=exp_h, json={"review_state": "confirmed"}).status_code == 403
    assert client.get("/api/v1/users", headers=exp_h).status_code == 403

    # Export action is recorded in append-only audit logs
    audit_logs = client.get("/api/v1/audit-logs?action=event.export", headers=admin_h).json()
    assert audit_logs["total"] >= 1
    assert audit_logs["items"][0]["actor_username"] == "exporter_user"


def test_camera_health_exposes_technical_plan_minimum_contract_fields(backend_env, auth_headers_factory):
    client = backend_env["client"]
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")

    now_unix = time.time()
    bridge_payload = {
        "updated_unix": now_unix,
        "updated_at": "2026-12-21T20:00:00+00:00",
        "health_ttl_seconds": 30.0,
        "cameras": {
            "CAM_PLAN_01": {
                "camera_id": "CAM_PLAN_01",
                "status": "online",
                "state": "online",
                "last_frame_at": "2026-12-21T19:59:59+00:00",
                "updated_at": "2026-12-21T20:00:00+00:00",
                "tracker_epoch": 4,
                "gap_intervals": [{"type": "capture_outage", "duration_seconds": 1.5}],
                "clock_uncertainty_ms": 120.0,
                "clock_sync_verified": False,
            }
        },
    }
    backend_env["bridge_status_path"].write_text(json.dumps(bridge_payload), encoding="utf-8")

    resp = client.get("/api/v1/cameras/CAM_PLAN_01/health", headers=op_h)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    for required_field in (
        "camera_id",
        "state",
        "last_frame_at",
        "updated_at",
        "gap_intervals",
        "clock_uncertainty_ms",
        "tracker_epoch",
    ):
        assert required_field in body
    assert body["state"] == "online"
    assert body["tracker_epoch"] == 4
    assert body["clock_uncertainty_ms"] == 120.0
    assert body["clock_sync_verified"] is False
    assert len(body["gap_intervals"]) == 1


def test_evidence_pending_expired_and_authorization_revocation(backend_env, auth_headers_factory):
    client = backend_env["client"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")
    rev_h = auth_headers_factory("reviewer_user", "ReviewerPass123!")

    clip_dir = backend_env["evidence_root"] / "CAM_01"
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / "valid_clip.mp4").write_bytes(b"clip-bytes")

    # Pending evidence reports available=False and no playback_reference
    pending = client.post(
        "/api/v1/evidence/metadata",
        headers=op_h,
        json={
            "camera_id": "CAM_01",
            "recording_locator": "CAM_01/valid_clip.mp4",
            "clip_interval": {"start_sec": 0.0, "end_sec": 5.0},
            "status": "pending",
        },
    ).json()
    assert pending["status"] == "pending"
    assert pending["available"] is False
    assert pending["playback_reference"] is None

    # Past expires_at automatically renders evidence expired even when file exists
    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    expired = client.post(
        "/api/v1/evidence/metadata",
        headers=op_h,
        json={
            "camera_id": "CAM_01",
            "recording_locator": "CAM_01/valid_clip.mp4",
            "clip_interval": {"start_sec": 6.0, "end_sec": 12.0},
            "status": "available",
            "expires_at": past_iso,
        },
    ).json()
    assert expired["status"] == "expired"
    assert expired["available"] is False
    assert expired["playback_reference"] is None
    assert expired["unavailability_reason"] == "evidence_expired"

    # Active future evidence is accessible by Reviewer, then immediately blocked upon role revocation
    future_iso = (datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat()
    active = client.post(
        "/api/v1/evidence/metadata",
        headers=op_h,
        json={
            "camera_id": "CAM_01",
            "recording_locator": "CAM_01/valid_clip.mp4",
            "clip_interval": {"start_sec": 13.0, "end_sec": 20.0},
            "status": "available",
            "expires_at": future_iso,
        },
    ).json()
    assert active["available"] is True
    assert client.get(f"/api/v1/evidence/{active['evidence_id']}", headers=rev_h).status_code == 200

    # Revoke Reviewer role -> downgrade to Viewer -> evidence resolution is denied immediately
    rev_me = client.get("/api/v1/auth/me", headers=rev_h).json()
    assert client.put(
        f"/api/v1/users/{rev_me['id']}/roles",
        headers=admin_h,
        json={"role_names": ["Viewer"]},
    ).status_code == 200
    assert client.get(f"/api/v1/evidence/{active['evidence_id']}", headers=rev_h).status_code == 403


def test_outbox_failed_visibility_and_audited_replay_and_time_range_filter(backend_env, auth_headers_factory):
    client = backend_env["client"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")
    db_manager = backend_env["db_manager"]

    ev = client.post(
        "/api/v1/events",
        headers=op_h,
        json={
            "event_type": "zone_dwell",
            "rule_id": "replay_rule",
            "rule_version": "1.0.0",
            "site_id": "site_hq",
            "camera_id": "CAM_01",
            "occurrence_bucket": "replay-1",
        },
    ).json()["event"]

    # Bounded time range validation rejects inverted range
    t_now = datetime.now(timezone.utc)
    bad_range = client.get(
        "/api/v1/events",
        headers=op_h,
        params={
            "created_after": (t_now + timedelta(hours=1)).isoformat(),
            "created_before": (t_now - timedelta(hours=1)).isoformat(),
        },
    )
    assert bad_range.status_code == 422

    # Mark outbox row dead_letter to verify admin visibility and safe auditable replay
    with db_manager.session_factory() as db:
        ob = db.query(OutboxEvent).filter_by(aggregate_id=ev["event_id"]).one()
        ob.status = "dead_letter"
        ob.attempts = 3
        ob.last_error = "Simulated broker error"
        outbox_id = ob.id
        db.commit()

    # Non-admin cannot view or replay outbox
    assert client.get("/api/v1/outbox", headers=op_h).status_code == 403
    assert client.post(f"/api/v1/outbox/{outbox_id}/replay", headers=op_h).status_code == 403

    # Admin lists dead_letter outbox items and replays safely
    dl = client.get("/api/v1/outbox?status=dead_letter", headers=admin_h)
    assert dl.status_code == 200
    assert dl.json()["total"] == 1
    assert dl.json()["items"][0]["id"] == outbox_id

    replayed = client.post(f"/api/v1/outbox/{outbox_id}/replay", headers=admin_h)
    assert replayed.status_code == 200
    assert replayed.json()["status"] == "pending"
    assert replayed.json()["attempts"] == 0

    # Replay recorded in audit logs
    audit_replay = client.get("/api/v1/audit-logs?action=outbox.replay", headers=admin_h).json()
    assert audit_replay["total"] == 1


def test_person4_handover_openapi_surface_contract(backend_env):
    client = backend_env["client"]
    paths = client.get("/api/v1/openapi.json").json()["paths"]
    expected_p4_paths = [
        "/api/v1/health",
        "/api/v1/ready",
        "/api/v1/auth/register",
        "/api/v1/auth/login",
        "/api/v1/auth/refresh",
        "/api/v1/auth/logout",
        "/api/v1/auth/me",
        "/api/v1/auth/change-password",
        "/api/v1/auth/mfa/enroll",
        "/api/v1/auth/mfa/enable",
        "/api/v1/auth/mfa/verify",
        "/api/v1/auth/mfa/disable",
        "/api/v1/auth/sso/status",
        "/api/v1/auth/sso/authorize",
        "/api/v1/users",
        "/api/v1/roles",
        "/api/v1/permissions",
        "/api/v1/cameras",
        "/api/v1/cameras/{camera_identifier}/health",
        "/api/v1/cases",
        "/api/v1/cases/{case_identifier}",
        "/api/v1/cases/{case_identifier}/events/{event_identifier}",
        "/api/v1/vms/health",
        "/api/v1/vms/cameras",
        "/api/v1/observations",
        "/api/v1/observations/sync-bridge",
        "/api/v1/tracks",
        "/api/v1/events",
        "/api/v1/events/export",
        "/api/v1/events/{event_identifier}",
        "/api/v1/events/{event_identifier}/timeline",
        "/api/v1/events/{event_identifier}/review",
        "/api/v1/events/{event_identifier}/evidence",
        "/api/v1/reviews",
        "/api/v1/evidence/{evidence_identifier}",
        "/api/v1/evidence/metadata",
        "/api/v1/audit-logs",
        "/api/v1/outbox",
        "/api/v1/outbox/{outbox_id}/replay",
    ]
    for path in expected_p4_paths:
        assert path in paths, f"Person 4 handover contract path missing: {path}"
