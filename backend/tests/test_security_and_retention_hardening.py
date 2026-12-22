"""Regression tests for Person 3 site-scoped reviews/cameras/tracks, data retention purge, and assistant audit."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from backend.app.models.reliability import AuditLog
from backend.app.models.surveillance import EventRecord, EvidenceRecord, TrackingObservationRecord


def test_cross_site_reviews_cameras_tracks_are_strictly_isolated(backend_env, auth_headers_factory):
    client = backend_env["client"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")

    # Register cameras in site_A and site_B
    assert client.post(
        "/api/v1/cameras",
        headers=admin_h,
        json={"camera_id": "CAM_ISO_A", "site_id": "site_A", "name": "Cam A", "status": "online"},
    ).status_code == 201
    assert client.post(
        "/api/v1/cameras",
        headers=admin_h,
        json={"camera_id": "CAM_ISO_B", "site_id": "site_B", "name": "Cam B", "status": "online"},
    ).status_code == 201

    # Ingest observations & events in both sites
    for cam_id, site_id, note in (
        ("CAM_ISO_A", "site_A", "Public Site A note"),
        ("CAM_ISO_B", "site_B", "CONFIDENTIAL Site B note"),
    ):
        assert client.post(
            "/api/v1/observations",
            headers=admin_h,
            json={
                "camera_id": cam_id,
                "frame_id": 1,
                "frame_timestamp": 10.0,
                "timestamp_source": "host_wall_clock",
                "local_track_id": 1,
                "tracker_epoch": 1,
                "track_segment_id": f"{cam_id}:E1:L1",
                "bbox": [10.0, 10.0, 60.0, 120.0],
                "confidence": 0.9,
            },
        ).status_code == 201
        ev = client.post(
            "/api/v1/events",
            headers=admin_h,
            json={
                "event_type": "zone_dwell",
                "rule_id": "dwell_iso",
                "rule_version": "1.0.0",
                "site_id": site_id,
                "camera_id": cam_id,
                "occurrence_bucket": f"iso-{site_id}",
                "observed_interval": {"start_sec": 10.0, "end_sec": 15.0},
            },
        ).json()["event"]
        rev = client.post(
            f"/api/v1/events/{ev['event_id']}/review",
            headers=admin_h,
            json={"review_state": "confirmed", "note": note},
        )
        assert rev.status_code == 201
        if site_id == "site_B":
            ev_b_id = ev["event_id"]
            rev_b_id = rev.json()["id"]

    # Create Reviewer restricted strictly to site_A
    assert client.post(
        "/api/v1/users",
        headers=admin_h,
        json={
            "username": "rev_iso_a",
            "email": "rev_iso_a@example.com",
            "password": "ReviewerPass123!",
            "roles": ["Reviewer"],
            "allowed_sites": ["site_A"],
        },
    ).status_code == 201
    rev_a_h = auth_headers_factory("rev_iso_a", "ReviewerPass123!")

    # 1. GET /reviews must NEVER return site_B reviews
    rev_list = client.get("/api/v1/reviews", headers=rev_a_h)
    assert rev_list.status_code == 200
    assert all(r["event_id"] != ev_b_id for r in rev_list.json()["items"])

    # 2. GET /reviews?event_id=<site_B> and GET /reviews/<site_B_review_id> must return 403
    assert client.get(f"/api/v1/reviews?event_id={ev_b_id}", headers=rev_a_h).status_code == 403
    assert client.get(f"/api/v1/reviews/{rev_b_id}", headers=rev_a_h).status_code == 403

    # 3. Cameras and tracks are strictly site-scoped
    cams = client.get("/api/v1/cameras", headers=rev_a_h).json()["items"]
    assert [c["camera_id"] for c in cams] == ["CAM_ISO_A"]
    assert client.get("/api/v1/cameras/CAM_ISO_B", headers=rev_a_h).status_code == 403
    assert client.get("/api/v1/cameras/CAM_ISO_B/health", headers=rev_a_h).status_code == 403

    tracks = client.get("/api/v1/tracks", headers=rev_a_h).json()["items"]
    assert [t["camera_id"] for t in tracks] == ["CAM_ISO_A"]
    assert client.get("/api/v1/tracks/CAM_ISO_B:E1:L1", headers=rev_a_h).status_code == 403


def test_data_retention_purge_respects_legal_hold_and_preserves_audit_logs(backend_env, auth_headers_factory):
    client = backend_env["client"]
    db_mgr = backend_env["db_manager"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")
    rev_h = auth_headers_factory("reviewer_user", "ReviewerPass123!")

    # Non-admin cannot run retention purge
    assert client.post("/api/v1/system/retention/run", headers=rev_h, json={"dry_run": True}).status_code == 403

    # Create 2 events: one held by a legal-hold case, one unprotected
    ev_held = client.post(
        "/api/v1/events",
        headers=admin_h,
        json={
            "event_type": "zone_dwell",
            "rule_id": "dwell_ret",
            "rule_version": "1.0.0",
            "site_id": "site_A",
            "camera_id": "CAM_RET",
            "occurrence_bucket": "ret-held",
            "observed_interval": {"start_sec": 1.0, "end_sec": 4.0},
        },
    ).json()["event"]
    ev_old = client.post(
        "/api/v1/events",
        headers=admin_h,
        json={
            "event_type": "zone_dwell",
            "rule_id": "dwell_ret",
            "rule_version": "1.0.0",
            "site_id": "site_A",
            "camera_id": "CAM_RET",
            "occurrence_bucket": "ret-old",
            "observed_interval": {"start_sec": 5.0, "end_sec": 9.0},
        },
    ).json()["event"]
    assert client.post(
        "/api/v1/cases",
        headers=admin_h,
        json={
            "title": "Legal Hold Case",
            "site_id": "site_A",
            "event_ids": [ev_held["event_id"]],
            "metadata": {"legal_hold": True},
        },
    ).status_code == 201

    # Backdate both events 60 days and add expired evidence
    old_ts = datetime.now(timezone.utc) - timedelta(days=60)
    with db_mgr.session_factory() as db:
        for ev_id in (ev_held["event_id"], ev_old["event_id"]):
            row = db.query(EventRecord).filter_by(event_id=ev_id).one()
            row.created_at = old_ts
        db.add(
            EvidenceRecord(
                evidence_id="evd-expired-ret-test",
                event_id=ev_old["event_id"],
                camera_id="CAM_RET",
                storage_key="CAM_RET/old.mp4",
                clip_interval={"start_sec": 5.0, "end_sec": 9.0},
                status="expired",
                expires_at=old_ts.isoformat(),
            )
        )
        db.commit()
        audit_count_before = db.query(AuditLog).count()

    # Dry run reports counts without deleting
    dry = client.post(
        "/api/v1/system/retention/run",
        headers=admin_h,
        json={"event_retention_days": 30, "observation_retention_days": 7, "dry_run": True},
    )
    assert dry.status_code == 200
    assert dry.json()["counts"]["events"] == 1
    assert dry.json()["counts"]["evidence"] == 1
    assert dry.json()["counts"]["legal_hold_events_protected"] == 1
    assert client.get(f"/api/v1/events/{ev_old['event_id']}", headers=admin_h).status_code == 200

    # Live execute deletes unprotected old event & expired evidence, preserves legal-hold event & audit_logs
    live = client.post(
        "/api/v1/system/retention/run",
        headers=admin_h,
        json={"event_retention_days": 30, "observation_retention_days": 7, "dry_run": False},
    )
    assert live.status_code == 200
    assert live.json()["counts"]["events"] == 1
    assert live.json()["counts"]["audit_logs_deleted"] == 0
    assert client.get(f"/api/v1/events/{ev_old['event_id']}", headers=admin_h).status_code == 404
    assert client.get(f"/api/v1/events/{ev_held['event_id']}", headers=admin_h).status_code == 200

    with db_mgr.session_factory() as db:
        assert db.query(AuditLog).count() >= audit_count_before + 2


def test_assistant_audit_records_metadata_without_raw_prompt(backend_env, auth_headers_factory):
    client = backend_env["client"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")
    rev_h = auth_headers_factory("reviewer_user", "ReviewerPass123!")

    resp = client.post(
        "/api/v1/system/assistant-audit",
        headers=rev_h,
        json={
            "case_id": None,
            "status": "answered",
            "language": "ar",
            "retrieval_mode": "hybrid",
            "source_ids": ["SOP-SEC-001-AR:rev2:s1"],
            "model_version": "qwen3:4b",
            "index_version": "hybrid-v1",
            "latency_ms": 412.5,
        },
    )
    assert resp.status_code == 201
    logs = client.get("/api/v1/audit-logs?action=assistant.query", headers=admin_h).json()["items"]
    assert len(logs) >= 1
    assert logs[0]["metadata"]["language"] == "ar"
    assert "prompt" not in logs[0]["metadata"]
