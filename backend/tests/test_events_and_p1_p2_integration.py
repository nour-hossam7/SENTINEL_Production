"""Tests for Person 1 & Person 2 integration, idempotent event ingestion, and live_bridge sync."""
from __future__ import annotations

import json
import sqlite3
import time

from multi_camera_intelligence.metadata import make_idempotent_event_id

from backend.app.models.reliability import OutboxEvent
from backend.app.models.surveillance import EventRecord


def test_tracking_observation_contract_strips_appearance_feature_and_preserves_scope(
    backend_env, auth_headers_factory
):
    client = backend_env["client"]
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")

    obs_payload = {
        "camera_id": "CAM_01",
        "frame_id": 12,
        "frame_timestamp": 100.5,
        "timestamp_source": "source_pts",
        "timestamp_uncertainty_ms": 25.0,
        "local_track_id": 7,
        "tracker_epoch": 2,
        "track_segment_id": "CAM_01:E2:L7",
        "bbox": [10.0, 20.0, 80.0, 190.0],
        "confidence": 0.91,
        "appearance_feature": [0.1, 0.2, 0.3, 0.4],
        "camera_health_state": "online",
        "coverage_gap_active": False,
        "frame_size": [1280, 720],
    }
    resp = client.post("/api/v1/observations", headers=op_h, json=obs_payload)
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["camera_id"] == "CAM_01"
    assert body["tracker_epoch"] == 2
    assert body["local_track_id"] == 7
    assert body["track_segment_id"] == "CAM_01:E2:L7"
    assert "appearance_feature" not in body

    # Same local_track_id in a different epoch creates a distinct segment (no collision)
    obs_epoch3 = dict(obs_payload, tracker_epoch=3, track_segment_id="CAM_01:E3:L7")
    r3 = client.post("/api/v1/observations", headers=op_h, json=obs_epoch3)
    assert r3.status_code == 201

    # Reusing CAM_01:E2:L7 for a different camera must fail scope validation
    bad_scope = dict(obs_payload, camera_id="CAM_02", frame_id=13)
    r_bad = client.post("/api/v1/observations", headers=op_h, json=bad_scope)
    assert r_bad.status_code == 422

    tracks = client.get("/api/v1/tracks", headers=op_h).json()
    assert tracks["total"] == 2
    assert {t["segment_id"] for t in tracks["items"]} == {"CAM_01:E2:L7", "CAM_01:E3:L7"}
    assert all(t["identity_verified"] is False for t in tracks["items"])


def test_idempotent_event_ingestion_deterministic_ids_and_duplicate_replay(backend_env, auth_headers_factory):
    client = backend_env["client"]
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")
    db_manager = backend_env["db_manager"]

    expected_id = make_idempotent_event_id(
        site_id="hq",
        rule_id="zone_dwell_entry",
        rule_version="1.2.0",
        camera_id="CAM_01",
        zone_id="entry_zone",
        segment_id="CAM_01:E1:L4",
        occurrence_bucket="12.5",
    )
    payload = {
        "event_id": expected_id,
        "event_type": "zone_dwell",
        "rule_id": "zone_dwell_entry",
        "rule_version": "1.2.0",
        "site_id": "hq",
        "camera_id": "CAM_01",
        "zone_id": "entry_zone",
        "segment_id": "CAM_01:E1:L4",
        "observed_interval": {"start_sec": 12.5, "end_sec": 18.0, "duration_sec": 5.5},
        "quality_state": "valid",
        "clock_uncertainty_ms": 50.0,
        "identity_verified": True,  # Backend MUST force False on automated ingestion
        "evidence_refs": [
            {
                "camera_id": "CAM_01",
                "recording_locator": "",
                "clip_interval": {"start_sec": 10.5, "end_sec": 20.0, "duration_sec": 9.5},
                "status": "unavailable",
            }
        ],
    }

    r1 = client.post("/api/v1/events", headers=op_h, json=payload)
    assert r1.status_code == 201, r1.text
    d1 = r1.json()
    assert d1["created"] is True
    assert d1["idempotent_replay"] is False
    assert d1["outbox_enqueued"] is True
    assert d1["event"]["event_id"] == expected_id
    assert d1["event"]["identity_verified"] is False
    assert d1["event"]["review_state"] == "pending"

    # Replaying identical event returns 200 without duplicating DB event or outbox row
    r2 = client.post("/api/v1/events", headers=op_h, json=payload)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["created"] is False
    assert d2["idempotent_replay"] is True
    assert d2["outbox_enqueued"] is False
    assert d2["event"]["event_id"] == expected_id

    with db_manager.session_factory() as db:
        assert db.query(EventRecord).filter_by(event_id=expected_id).count() == 1
        assert db.query(OutboxEvent).filter_by(aggregate_id=expected_id).count() == 1

    # Invalid non-deterministic event_id format is rejected
    bad_ev = dict(payload, event_id="arbitrary-non-sentinel-id")
    assert client.post("/api/v1/events", headers=op_h, json=bad_ev).status_code == 422


def test_review_state_normalization_and_human_identity_verification(backend_env, auth_headers_factory):
    client = backend_env["client"]
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")
    rev_h = auth_headers_factory("reviewer_user", "ReviewerPass123!")

    ev = client.post(
        "/api/v1/events",
        headers=op_h,
        json={
            "event_type": "zone_dwell",
            "rule_id": "dwell_norm",
            "rule_version": "1.0.0",
            "camera_id": "CAM_01",
            "occurrence_bucket": "bucket-norm",
            "observed_interval": {"start_sec": 1.0, "end_sec": 4.0},
        },
    ).json()["event"]

    # Normalize human-readable alias "Pending Review" -> "pending" and "uncertain" -> "uncertain"
    r1 = client.post(
        f"/api/v1/events/{ev['event_id']}/review",
        headers=rev_h,
        json={"review_state": "Pending Review", "note": "Need closer inspection"},
    )
    assert r1.status_code == 201
    assert r1.json()["new_state"] == "pending"

    r2 = client.post(
        f"/api/v1/events/{ev['event_id']}/review",
        headers=rev_h,
        json={"review_state": "confirmed", "note": "Confirmed visually", "identity_verified": True},
    )
    assert r2.status_code == 201
    assert r2.json()["previous_state"] == "pending"
    assert r2.json()["new_state"] == "confirmed"

    timeline = client.get(f"/api/v1/events/{ev['event_id']}/timeline", headers=rev_h).json()
    assert timeline["event"]["review_state"] == "confirmed"
    assert timeline["event"]["identity_verified"] is True
    assert len(timeline["reviews"]) == 2


def test_live_bridge_status_and_sqlite_event_log_sync_and_camera_health(backend_env, auth_headers_factory):
    client = backend_env["client"]
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")

    # Write realistic Person 1/2 bridge_status.json and legacy events.sqlite3
    now_unix = time.time()
    bridge_payload = {
        "updated_unix": now_unix,
        "health_ttl_seconds": 30.0,
        "run_partial": False,
        "cameras": {
            "HallWide": {
                "camera_id": "HallWide",
                "status": "online",
                "epoch": 2,
                "stream_epoch": 2,
                "tracker_epoch": 2,
                "frames": 120,
                "dropped_frames": 1,
                "clock_alignment_method": "host_wall_clock_unverified",
                "clock_sync_verified": False,
                "clock_uncertainty_ms": None,
            }
        },
        "observation_segments": [
            {
                "segment_id": "HallWide:E2:L3",
                "camera_id": "HallWide",
                "tracker_epoch": 2,
                "local_track_id": 3,
                "start_sec": 10.0,
                "end_sec": 15.0,
                "coverage_state": "complete",
                "samples": 25,
                "mean_conf": 0.87,
            }
        ],
        "rule_events": [
            {
                "event_id": make_idempotent_event_id(
                    "default", "zone_dwell", "1.0.0", "HallWide", "hall", "HallWide:E2:L3", "10.0"
                ),
                "event_type": "zone_dwell",
                "rule_id": "zone_dwell",
                "rule_version": "1.0.0",
                "camera_id": "HallWide",
                "zone_id": "hall",
                "segment_id": "HallWide:E2:L3",
                "observed_interval": {"start_sec": 10.0, "end_sec": 15.0, "duration_sec": 5.0},
                "quality_state": "valid",
                "review_state": "pending",
            }
        ],
    }
    backend_env["bridge_status_path"].write_text(json.dumps(bridge_payload), encoding="utf-8")

    # Legacy live_bridge.py events.sqlite3 event_log table
    conn = sqlite3.connect(backend_env["bridge_events_db"])
    conn.execute(
        "CREATE TABLE event_log (key TEXT PRIMARY KEY, event_type TEXT NOT NULL, timestamp REAL, camera TEXT, details_json TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO event_log VALUES (?, ?, ?, ?, ?)",
        ("HallWide:E2:L3:transition", "room_transition", 15.2, "HallWide", json.dumps({"room": "Hall"})),
    )
    conn.commit()
    conn.close()

    sync1 = client.post("/api/v1/observations/sync-bridge", headers=op_h)
    assert sync1.status_code == 200, sync1.text
    s1 = sync1.json()
    assert s1["cameras_synced"] == 1
    assert s1["segments_synced"] == 1
    assert s1["events_created"] == 2
    assert s1["events_replayed"] == 0
    assert s1["bridge_status_fresh"] is True

    # Second sync is completely idempotent
    sync2 = client.post("/api/v1/observations/sync-bridge", headers=op_h).json()
    assert sync2["events_created"] == 0
    assert sync2["events_replayed"] == 2

    # CameraHealth respects clock_sync_verified=False and bridge snapshot freshness
    health = client.get("/api/v1/cameras/HallWide/health", headers=op_h)
    assert health.status_code == 200
    h_data = health.json()
    assert h_data["source"] == "bridge_status.json"
    assert h_data["clock_sync_verified"] is False
    assert h_data["bridge_snapshot_fresh"] is True
    assert h_data["health"]["tracker_epoch"] == 2
