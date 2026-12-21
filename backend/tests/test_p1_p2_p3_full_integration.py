"""End-to-end Person 1 -> Person 2 -> Person 3 integration and site/case authorization tests."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

from multi_camera_intelligence.metadata import validate_observation_contract
from multi_camera_intelligence.rules import RuleEngine, ZoneDwellRule

from backend.app.workers.outbox_worker import OutboxWorker


def test_end_to_end_person1_bytetrack_to_person2_rules_to_person3_backend(
    backend_env, auth_headers_factory
):
    """Exercise real Ultralytics BYTETracker -> TrackingObservation -> Person 2 RuleEngine -> Person 3 API/Cases/Outbox."""
    client = backend_env["client"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")
    rev_h = auth_headers_factory("reviewer_user", "ReviewerPass123!")
    exp_h = auth_headers_factory("exporter_user", "ExporterPass123!")

    # Stage a real local clip placeholder under evidence_storage_root
    clip_dir = Path(backend_env["evidence_root"]) / "CAM_GATE"
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / "gate_clip.mp4").write_bytes(b"synthetic-mp4-evidence-bytes")

    # Stage 1 (Person 1): Real Ultralytics BYTETracker (lap-backed) on 6 consecutive frames
    tracker = BYTETracker(
        SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=0.25,
            track_low_thresh=0.1,
            new_track_thresh=0.25,
            track_buffer=90,
            match_thresh=0.8,
            fuse_score=True,
            frame_rate=25,
        )
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    p1_observations: list[dict] = []
    for idx in range(1, 7):
        det_tensor = torch.tensor([[100.0 + idx, 100.0, 200.0 + idx, 260.0, 0.92, 0.0]], dtype=torch.float32)
        boxes = Boxes(det_tensor, orig_shape=(360, 640))
        tracked = tracker.update(boxes, frame)
        assert len(tracked) == 1
        x1, y1, x2, y2, track_id, conf = (
            float(tracked[0][0]),
            float(tracked[0][1]),
            float(tracked[0][2]),
            float(tracked[0][3]),
            int(tracked[0][4]),
            float(tracked[0][5]),
        )
        obs = {
            "camera_id": "CAM_GATE",
            "camera": "CAM_GATE",
            "frame_id": idx,
            "frame": idx,
            "frame_timestamp": float(idx),
            "time": float(idx),
            "timestamp_source": "source_pts",
            "timestamp_uncertainty_ms": 20.0,
            "local_track_id": track_id,
            "local_id": track_id,
            "tracker_epoch": 1,
            "track_segment_id": f"CAM_GATE:E1:L{track_id}",
            "key": f"CAM_GATE:E1:L{track_id}",
            "bbox": [x1, y1, x2, y2],
            "box": [x1, y1, x2, y2],
            "confidence": conf,
            "conf": conf,
            "appearance_feature": [0.25, 0.25, 0.25, 0.25],  # Ephemeral: must be stripped by P3
            "camera_health_state": "online",
            "coverage_gap_active": False,
            "frame_size": [640, 360],
        }
        assert validate_observation_contract(obs) == []
        p1_observations.append(obs)

    # Stage 2 (Person 2): Run real ZoneDwellRule via RuleEngine
    engine = RuleEngine(
        site_id="site_north",
        zone_rules=[
            ZoneDwellRule(
                rule_id="gate_dwell",
                rule_version="1.0.0",
                camera_id="CAM_GATE",
                zone_id="gate_zone",
                xyxy=(0.0, 0.0, 1.0, 1.0),
                dwell_seconds=3.0,
                debounce_seconds=0.0,
                cooldown_seconds=10.0,
            )
        ],
        camera_resolutions={"CAM_GATE": (640, 360)},
        recording_locators={"CAM_GATE": "CAM_GATE/gate_clip.mp4"},
    )
    p2_result = engine.evaluate(p1_observations)
    assert len(p2_result["events"]) == 1
    p2_event = p2_result["events"][0]
    assert p2_event["event_id"].startswith("evt-gate_dwell-")

    # Stage 3 (Person 3): Ingest observations, ingest RuleEvent, create Case, review, export, drain outbox
    for obs in p1_observations:
        obs_resp = client.post("/api/v1/observations", headers=op_h, json=obs)
        assert obs_resp.status_code == 201, obs_resp.text
        assert "appearance_feature" not in obs_resp.json()

    ev_resp = client.post("/api/v1/events", headers=op_h, json={**p2_event, "site_id": "site_north"})
    assert ev_resp.status_code == 201, ev_resp.text
    ev_data = ev_resp.json()["event"]
    assert ev_data["event_id"] == p2_event["event_id"]
    assert ev_data["identity_verified"] is False

    # Create Case and link ingested event
    case_resp = client.post(
        "/api/v1/cases",
        headers=rev_h,
        json={
            "title": "Gate Dwell Investigation",
            "description": "Triggered by Person 2 ZoneDwellRule",
            "site_id": "site_north",
            "priority": "high",
            "event_ids": [ev_data["event_id"]],
        },
    )
    assert case_resp.status_code == 201, case_resp.text
    case_data = case_resp.json()
    assert case_data["case_id"].startswith("case-")
    assert case_data["event_ids"] == [ev_data["event_id"]]

    # Reviewer verifies timeline, evidence availability, and submits confirmed review
    timeline = client.get(f"/api/v1/events/{ev_data['event_id']}/timeline", headers=rev_h)
    assert timeline.status_code == 200
    assert timeline.json()["segment"]["segment_id"] == p1_observations[0]["track_segment_id"]
    assert len(timeline.json()["evidence"]) == 1
    assert timeline.json()["evidence"][0]["available"] is True

    review = client.post(
        f"/api/v1/events/{ev_data['event_id']}/review",
        headers=rev_h,
        json={"review_state": "confirmed", "note": "Verified on P1->P2->P3 flow"},
    )
    assert review.status_code == 201

    # Exporter exports site_north events
    exported = client.get("/api/v1/events/export?site_id=site_north", headers=exp_h)
    assert exported.status_code == 200
    assert exported.json()["count"] == 1
    assert "appearance_feature" not in str(exported.json())

    # Outbox worker drains ingested + reviewed outbox messages cleanly
    outbox_summary = OutboxWorker(backend_env["db_manager"], backend_env["settings"]).run_once()
    assert outbox_summary.delivered == 2

    # Admin verifies audit trail captured ingest, case creation, review, and export
    audits = client.get("/api/v1/audit-logs?limit=50", headers=admin_h).json()
    actions = {item["action"] for item in audits["items"]}
    assert {"event.ingest", "case.create", "event.review", "event.export"}.issubset(actions)


def test_site_and_case_scoped_authorization_isolates_cross_site_access(
    backend_env, auth_headers_factory
):
    client = backend_env["client"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")

    # Admin creates a Reviewer restricted strictly to site_north
    create_rev = client.post(
        "/api/v1/users",
        headers=admin_h,
        json={
            "username": "north_reviewer",
            "email": "north.reviewer@sentinel.example.com",
            "password": "NorthReview123!",
            "role_names": ["Reviewer"],
            "allowed_sites": ["site_north"],
        },
    )
    assert create_rev.status_code == 201, create_rev.text
    north_h = auth_headers_factory("north_reviewer", "NorthReview123!")
    assert client.get("/api/v1/auth/me", headers=north_h).json()["allowed_sites"] == ["site_north"]

    # Create one event + evidence + case on site_north and one on site_south
    north_ev = client.post(
        "/api/v1/events",
        headers=op_h,
        json={
            "event_type": "zone_dwell",
            "rule_id": "site_rule",
            "rule_version": "1.0.0",
            "site_id": "site_north",
            "camera_id": "CAM_N",
            "occurrence_bucket": "n1",
            "evidence_refs": [
                {"camera_id": "CAM_N", "recording_locator": "", "clip_interval": {"start_sec": 0.0, "end_sec": 4.0}}
            ],
        },
    ).json()["event"]

    south_ev = client.post(
        "/api/v1/events",
        headers=op_h,
        json={
            "event_type": "zone_dwell",
            "rule_id": "site_rule",
            "rule_version": "1.0.0",
            "site_id": "site_south",
            "camera_id": "CAM_S",
            "occurrence_bucket": "s1",
            "evidence_refs": [
                {"camera_id": "CAM_S", "recording_locator": "", "clip_interval": {"start_sec": 0.0, "end_sec": 4.0}}
            ],
        },
    ).json()["event"]

    south_evidence = client.get(f"/api/v1/events/{south_ev['event_id']}/evidence", headers=admin_h).json()[0]

    north_case = client.post(
        "/api/v1/cases",
        headers=north_h,
        json={"title": "North Case", "site_id": "site_north", "event_ids": [north_ev["event_id"]]},
    )
    assert north_case.status_code == 201
    south_case = client.post(
        "/api/v1/cases",
        headers=admin_h,
        json={"title": "South Case", "site_id": "site_south", "event_ids": [south_ev["event_id"]]},
    ).json()

    # north_reviewer lists ONLY site_north events and cases
    listed_events = client.get("/api/v1/events", headers=north_h).json()
    assert listed_events["total"] == 1
    assert listed_events["items"][0]["site_id"] == "site_north"

    listed_cases = client.get("/api/v1/cases", headers=north_h).json()
    assert listed_cases["total"] == 1
    assert listed_cases["items"][0]["site_id"] == "site_north"

    # Cross-site access to site_south MUST return 403 site_access_denied across all endpoints
    assert client.get(f"/api/v1/events/{south_ev['event_id']}", headers=north_h).status_code == 403
    assert client.get(f"/api/v1/events/{south_ev['event_id']}/timeline", headers=north_h).status_code == 403
    assert client.get(f"/api/v1/events/{south_ev['event_id']}/evidence", headers=north_h).status_code == 403
    assert client.get(f"/api/v1/evidence/{south_evidence['evidence_id']}", headers=north_h).status_code == 403
    assert client.post(
        f"/api/v1/events/{south_ev['event_id']}/review",
        headers=north_h,
        json={"review_state": "confirmed"},
    ).status_code == 403
    assert client.get(f"/api/v1/cases/{south_case['case_id']}", headers=north_h).status_code == 403
    assert client.patch(
        f"/api/v1/cases/{south_case['case_id']}",
        headers=north_h,
        json={"status": "closed"},
    ).status_code == 403
    assert client.post(
        "/api/v1/cases",
        headers=north_h,
        json={"title": "Unauthorized South Case", "site_id": "site_south"},
    ).status_code == 403
    assert client.post(
        f"/api/v1/cases/{north_case.json()['case_id']}/events/{south_ev['event_id']}",
        headers=north_h,
    ).status_code == 403
