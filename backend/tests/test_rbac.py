"""Tests for server-side RBAC enforcement across Admin, Operator, Reviewer, and Viewer roles."""
from __future__ import annotations


def test_unauthenticated_requests_are_denied_by_default(backend_env):
    client = backend_env["client"]
    protected = [
        ("GET", "/api/v1/users"),
        ("GET", "/api/v1/roles"),
        ("GET", "/api/v1/cameras"),
        ("GET", "/api/v1/observations"),
        ("GET", "/api/v1/tracks"),
        ("GET", "/api/v1/events"),
        ("GET", "/api/v1/reviews"),
        ("GET", "/api/v1/audit-logs"),
        ("GET", "/api/v1/vms/health"),
    ]
    for method, path in protected:
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} unexpectedly returned {resp.status_code}"


def test_role_permission_matrix_and_privilege_escalation_prevention(backend_env, auth_headers_factory):
    client = backend_env["client"]
    admin_h = auth_headers_factory("admin_user", "AdminPass123!")
    operator_h = auth_headers_factory("operator_user", "OperatorPass123!")
    reviewer_h = auth_headers_factory("reviewer_user", "ReviewerPass123!")
    viewer_h = auth_headers_factory("viewer_user", "ViewerPass123!")

    # Admin can create cameras, manage users/roles, and view audit logs
    cam_resp = client.post(
        "/api/v1/cameras",
        headers=admin_h,
        json={"camera_id": "CAM_RBAC_01", "name": "Lobby Cam", "location": "Lobby"},
    )
    assert cam_resp.status_code == 201
    assert client.get("/api/v1/users", headers=admin_h).status_code == 200
    assert client.get("/api/v1/roles", headers=admin_h).status_code == 200
    assert client.get("/api/v1/audit-logs", headers=admin_h).status_code == 200

    # Operator can ingest events & view VMS, but CANNOT manage users/roles/cameras/audit/reviews
    ev_payload = {
        "event_type": "zone_dwell",
        "rule_id": "zone_dwell_lobby",
        "rule_version": "1.0.0",
        "camera_id": "CAM_RBAC_01",
        "zone_id": "lobby_zone",
        "occurrence_bucket": "bucket-1",
        "observed_interval": {"start_sec": 1.0, "end_sec": 5.0, "duration_sec": 4.0},
    }
    ev_resp = client.post("/api/v1/events", headers=operator_h, json=ev_payload)
    assert ev_resp.status_code == 201
    event_id = ev_resp.json()["event"]["event_id"]

    assert client.get("/api/v1/vms/health", headers=operator_h).status_code == 200
    assert client.get("/api/v1/users", headers=operator_h).status_code == 403
    assert client.get("/api/v1/audit-logs", headers=operator_h).status_code == 403
    assert client.post("/api/v1/cameras", headers=operator_h, json={"camera_id": "CAM_X", "name": "X"}).status_code == 403
    assert client.post(
        f"/api/v1/events/{event_id}/review",
        headers=operator_h,
        json={"review_state": "confirmed"},
    ).status_code == 403

    # Reviewer can review events and read evidence, but CANNOT ingest events or manage users/audit
    rev_resp = client.post(
        f"/api/v1/events/{event_id}/review",
        headers=reviewer_h,
        json={"review_state": "confirmed", "note": "Verified by reviewer"},
    )
    assert rev_resp.status_code == 201
    assert client.get(f"/api/v1/events/{event_id}/evidence", headers=reviewer_h).status_code == 200
    assert client.post("/api/v1/events", headers=reviewer_h, json=ev_payload).status_code == 403
    assert client.get("/api/v1/audit-logs", headers=reviewer_h).status_code == 403
    assert client.get("/api/v1/users", headers=reviewer_h).status_code == 403

    # Viewer has strictly read-only access to cameras, tracks, and events
    assert client.get("/api/v1/cameras", headers=viewer_h).status_code == 200
    assert client.get("/api/v1/tracks", headers=viewer_h).status_code == 200
    assert client.get("/api/v1/events", headers=viewer_h).status_code == 200
    assert client.post("/api/v1/events", headers=viewer_h, json=ev_payload).status_code == 403
    assert client.post(
        f"/api/v1/events/{event_id}/review",
        headers=viewer_h,
        json={"review_state": "rejected"},
    ).status_code == 403
    assert client.get(f"/api/v1/events/{event_id}/evidence", headers=viewer_h).status_code == 403
    assert client.get("/api/v1/audit-logs", headers=viewer_h).status_code == 403

    # Privilege escalation prevention: Viewer / Operator / Reviewer cannot assign Admin role to themselves
    viewer_me = client.get("/api/v1/auth/me", headers=viewer_h).json()
    for low_headers in (viewer_h, operator_h, reviewer_h):
        esc = client.put(
            f"/api/v1/users/{viewer_me['id']}/roles",
            headers=low_headers,
            json={"role_names": ["Admin"]},
        )
        assert esc.status_code == 403
        create_role = client.post(
            "/api/v1/roles",
            headers=low_headers,
            json={"name": "SuperEscalated", "permission_names": ["users:write"]},
        )
        assert create_role.status_code == 403

    # Admin CAN create a custom role and assign it cleanly
    custom = client.post(
        "/api/v1/roles",
        headers=admin_h,
        json={"name": "Auditor", "description": "Read-only audit access", "permission_names": ["audit:read"]},
    )
    assert custom.status_code == 201
    assigned = client.put(
        f"/api/v1/users/{viewer_me['id']}/roles",
        headers=admin_h,
        json={"role_names": ["Viewer", "Auditor"]},
    )
    assert assigned.status_code == 200
    assert sorted(assigned.json()["roles"]) == ["Auditor", "Viewer"]
    assert client.get("/api/v1/audit-logs", headers=viewer_h).status_code == 200
