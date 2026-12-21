"""API smoke tests: health/readiness, OpenAPI schema, correlation IDs, pagination, and full workflow."""
from __future__ import annotations

from backend.app.workers.outbox_worker import OutboxWorker


def test_health_ready_openapi_and_correlation_id_header(backend_env):
    client = backend_env["client"]

    h = client.get("/health", headers={"X-Request-ID": "req-smoke-001"})
    assert h.status_code == 200
    assert h.headers["X-Request-ID"] == "req-smoke-001"
    assert h.json()["status"] == "ok"

    h_v1 = client.get("/api/v1/health")
    assert h_v1.status_code == 200
    assert h_v1.headers.get("X-Request-ID")

    ready = client.get("/api/v1/ready")
    assert ready.status_code == 200
    r_data = ready.json()
    assert r_data["status"] == "ready"
    assert r_data["database"] == "ok"
    assert r_data["vms_adapter"] == "mock"
    assert r_data["oidc_configured"] is False

    openapi = client.get("/api/v1/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    for required_path in (
        "/api/v1/auth/login",
        "/api/v1/auth/refresh",
        "/api/v1/auth/mfa/enroll",
        "/api/v1/users",
        "/api/v1/roles",
        "/api/v1/cameras",
        "/api/v1/observations",
        "/api/v1/tracks",
        "/api/v1/events",
        "/api/v1/reviews",
        "/api/v1/evidence/metadata",
        "/api/v1/audit-logs",
    ):
        assert required_path in paths, f"Missing OpenAPI route: {required_path}"


def test_end_to_end_api_pagination_and_full_lifecycle(backend_env, auth_headers_factory):
    client = backend_env["client"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")
    op_h = auth_headers_factory("operator_user", "OperatorPass123!")
    rev_h = auth_headers_factory("reviewer_user", "ReviewerPass123!")

    # Admin registers camera
    assert client.post(
        "/api/v1/cameras",
        headers=admin_h,
        json={"camera_id": "CAM_E2E", "name": "E2E Camera", "location": "Gate A"},
    ).status_code == 201

    # Operator ingests 3 observations & 3 events
    for idx in range(1, 4):
        assert client.post(
            "/api/v1/observations",
            headers=op_h,
            json={
                "camera_id": "CAM_E2E",
                "frame_id": idx,
                "frame_timestamp": float(idx),
                "local_track_id": 1,
                "tracker_epoch": 1,
                "track_segment_id": "CAM_E2E:E1:L1",
                "bbox": [5.0, 5.0, 50.0, 120.0],
                "confidence": 0.9,
            },
        ).status_code == 201
        assert client.post(
            "/api/v1/events",
            headers=op_h,
            json={
                "event_type": "zone_dwell",
                "rule_id": "e2e_dwell",
                "rule_version": "1.0.0",
                "camera_id": "CAM_E2E",
                "segment_id": "CAM_E2E:E1:L1",
                "occurrence_bucket": f"b-{idx}",
                "observed_interval": {"start_sec": float(idx), "end_sec": float(idx + 3)},
            },
        ).status_code == 201

    # Pagination check
    page1 = client.get("/api/v1/events?limit=2&offset=0", headers=rev_h).json()
    page2 = client.get("/api/v1/events?limit=2&offset=2", headers=rev_h).json()
    assert page1["total"] == 3
    assert len(page1["items"]) == 2
    assert len(page2["items"]) == 1

    # Reviewer reviews first event
    target_event_id = page1["items"][0]["event_id"]
    rev = client.post(
        f"/api/v1/events/{target_event_id}/review",
        headers=rev_h,
        json={"review_state": "uncertain", "note": "Partial occlusion"},
    )
    assert rev.status_code == 201

    # Drain outbox via isolated worker
    summary = OutboxWorker(backend_env["db_manager"], backend_env["settings"]).run_once()
    assert summary.delivered == 4  # 3 ingested events + 1 review event
    assert summary.retried == 0
    assert summary.dead_lettered == 0
