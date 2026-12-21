"""Tests for VMS integration abstraction/mock adapter and secure Evidence management."""
from __future__ import annotations

import pytest

from backend.app.core.config import Settings
from backend.app.integrations.vms import (
    MockVMSAdapter,
    VMSConnectionError,
    VMSNotConfiguredError,
    create_vms_adapter,
)


def test_mock_vms_adapter_lifecycle_failures_and_unconfigured_factory(backend_env, auth_headers_factory):
    vms = MockVMSAdapter()
    assert vms.check_health().connected is False

    # Accessing while disconnected fails explicitly
    with pytest.raises(VMSConnectionError):
        vms.list_cameras()

    # Simulated connection failure
    vms.set_fail_connect(True)
    with pytest.raises(VMSConnectionError):
        vms.connect()
    assert vms.check_health().connected is False

    # Normal connection & metadata retrieval
    vms.set_fail_connect(False)
    assert vms.connect() is True
    cams = vms.list_cameras()
    assert len(cams) >= 2
    stream = vms.get_stream_metadata("CAM_01")
    assert stream is not None and stream.codec == "h264"
    recs = vms.list_recordings("CAM_01")
    assert len(recs) == 1
    # Unavailable mock recording never fabricates a playable URL
    playback = vms.get_playback_reference(recs[0].recording_id)
    assert playback.available is False
    assert playback.playback_reference is None

    vms.disconnect()
    assert vms.check_health().connected is False

    # Non-mock vendor adapter reports unconfigured honestly
    unconf = create_vms_adapter(Settings(env="test", database_url=backend_env["db_url"], vms_adapter="onvif"))
    assert unconf.is_mock is False
    assert unconf.check_health().status == "unconfigured"
    with pytest.raises(VMSNotConfiguredError):
        unconf.connect()

    # API VMS endpoints work when connected and report 503 when disconnected
    client = backend_env["client"]
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")
    assert client.get("/api/v1/vms/health", headers=op_h).json()["is_mock"] is True
    assert len(client.get("/api/v1/vms/cameras", headers=op_h).json()) >= 2

    backend_env["vms_adapter"].disconnect()
    assert client.get("/api/v1/vms/cameras", headers=op_h).status_code == 503


def test_evidence_available_unavailable_rbac_and_path_traversal_protection(backend_env, auth_headers_factory):
    client = backend_env["client"]
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")
    rev_h = auth_headers_factory("reviewer_user", "ReviewerPass123!")
    viewer_h = auth_headers_factory("viewer_user", "ViewerPass123!")

    # Create a real clip placeholder inside configured evidence_storage_root
    clip_dir = backend_env["evidence_root"] / "CAM_01"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_file = clip_dir / "clip_001.mp4"
    clip_file.write_bytes(b"fake-mp4-bytes-for-storage-existence-check")

    ev = client.post(
        "/api/v1/events",
        headers=op_h,
        json={
            "event_type": "zone_dwell",
            "rule_id": "dwell_ev",
            "rule_version": "1.0.0",
            "camera_id": "CAM_01",
            "occurrence_bucket": "ev-bucket-1",
            "observed_interval": {"start_sec": 5.0, "end_sec": 10.0},
        },
    ).json()["event"]

    # 1. Available evidence with valid relative storage key
    avail = client.post(
        "/api/v1/evidence/metadata",
        headers=op_h,
        json={
            "event_id": ev["event_id"],
            "camera_id": "CAM_01",
            "recording_locator": "CAM_01/clip_001.mp4",
            "clip_interval": {"start_sec": 3.0, "end_sec": 12.0},
        },
    )
    assert avail.status_code == 201, avail.text
    avail_data = avail.json()
    assert avail_data["available"] is True
    assert avail_data["status"] == "available"
    assert avail_data["playback_reference"] == f"/api/v1/evidence/{avail_data['evidence_id']}"
    # Raw host filesystem path MUST NOT appear in response
    assert str(backend_env["evidence_root"]) not in str(avail_data)

    # 2. Unavailable evidence (empty locator) never fabricates a playback URL
    unavail = client.post(
        "/api/v1/evidence/metadata",
        headers=op_h,
        json={
            "event_id": ev["event_id"],
            "camera_id": "CAM_01",
            "recording_locator": "",
            "clip_interval": {"start_sec": 20.0, "end_sec": 25.0},
            "status": "unavailable",
        },
    )
    assert unavail.status_code == 201
    unavail_data = unavail.json()
    assert unavail_data["available"] is False
    assert unavail_data["status"] == "unavailable"
    assert unavail_data["playback_reference"] is None
    assert unavail_data["unavailability_reason"] is not None

    # 3. Missing backing file on disk also reports unavailable (never fabricates URL)
    missing = client.post(
        "/api/v1/evidence/metadata",
        headers=op_h,
        json={
            "event_id": ev["event_id"],
            "camera_id": "CAM_01",
            "recording_locator": "CAM_01/does_not_exist.mp4",
            "clip_interval": {"start_sec": 30.0, "end_sec": 35.0},
            "status": "available",
        },
    )
    assert missing.status_code == 201
    assert missing.json()["available"] is False
    assert missing.json()["status"] == "unavailable"
    assert missing.json()["playback_reference"] is None

    # 4. Path traversal and raw OS path injection attempts are rejected with 422
    bad_paths = [
        "../secret.mp4",
        "CAM_01/../../etc/passwd",
        "/etc/passwd",
        "C:\\Windows\\system32\\cmd.exe",
        "CAM_01/bad\x00clip.mp4",
        "http://evil.example/fake.mp4",
    ]
    for bad_path in bad_paths:
        resp = client.post(
            "/api/v1/evidence/metadata",
            headers=op_h,
            json={
                "camera_id": "CAM_01",
                "recording_locator": bad_path,
                "clip_interval": {"start_sec": 1.0, "end_sec": 2.0},
            },
        )
        assert resp.status_code == 422, f"Expected 422 for {bad_path!r}, got {resp.status_code}"

    # 5. RBAC enforcement on evidence read
    assert client.get(f"/api/v1/evidence/{avail_data['evidence_id']}", headers=viewer_h).status_code == 403
    rev_get = client.get(f"/api/v1/evidence/{avail_data['evidence_id']}", headers=rev_h)
    assert rev_get.status_code == 200
    assert rev_get.json()["evidence_id"] == avail_data["evidence_id"]
