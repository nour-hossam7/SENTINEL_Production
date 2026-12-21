# SENTINEL Production — API Catalog & Integration Examples (Person 4)

All endpoints below are **implemented and verified in automated tests** on `/api/v1` (live OpenAPI specification: `GET /api/v1/openapi.json`, interactive Swagger UI: `GET /api/v1/docs`).

---

## 1. Complete Implemented Endpoint Catalog

| Method | Path | Purpose | Auth / Permission | Pagination / Filters | External Dependency |
|---|---|---|---|---|---|
| `GET` | `/health`, `/api/v1/health` | Liveness probe | Public | — | None |
| `GET` | `/ready`, `/api/v1/ready` | Readiness probe (DB, VMS, OIDC, bridge freshness) | Public | — | DB |
| `POST` | `/api/v1/auth/register` | Register least-privilege `Viewer` user | Public | — | DB |
| `POST` | `/api/v1/auth/login` | Authenticate (Argon2id + optional TOTP/recovery code) | Public | — | DB |
| `POST` | `/api/v1/auth/refresh` | Rotate refresh token (with family replay revocation) | Public (refresh token) | — | DB |
| `POST` | `/api/v1/auth/logout` | Revoke refresh session(s) | Authenticated | — | DB |
| `GET` | `/api/v1/auth/me` | Current user profile, roles & permissions | Authenticated | — | DB |
| `POST` | `/api/v1/auth/change-password` | Change password & revoke existing sessions | Authenticated | — | DB |
| `POST` | `/api/v1/auth/password-reset/request` | Initiate password reset (non-enumerating) | Public | — | Mail/delivery adapter deferred |
| `POST` | `/api/v1/auth/password-reset/confirm` | Consume single-use reset token | Public | — | DB |
| `POST` | `/api/v1/auth/mfa/enroll` | Generate encrypted TOTP secret & QR URI (once) | Authenticated | — | DB |
| `POST` | `/api/v1/auth/mfa/enable` | Verify TOTP & issue 8 one-time recovery codes | Authenticated | — | DB |
| `POST` | `/api/v1/auth/mfa/verify` | Verify TOTP or recovery code | Authenticated | — | DB |
| `POST` | `/api/v1/auth/mfa/disable` | Disable MFA (requires password + TOTP/recovery) | Authenticated | — | DB |
| `GET` | `/api/v1/auth/sso/status` | Report OIDC SSO configuration status | Public | — | Deferred IdP |
| `GET` | `/api/v1/auth/sso/authorize` | Build OIDC PKCE `S256` redirect URL (`503` if unconfigured) | Public | — | Deferred IdP |
| `GET` | `/api/v1/users` | Paginated user list | `users:read` | `limit`, `offset` | DB |
| `GET` | `/api/v1/users/{user_id}` | Single user detail | `users:read` | — | DB |
| `POST` | `/api/v1/users` | Create user with role assignments | `users:write` | — | DB |
| `PATCH` | `/api/v1/users/{user_id}` | Update user profile / active / verified flags | `users:write` | — | DB |
| `DELETE` | `/api/v1/users/{user_id}` | Delete user (cannot self-delete) | `users:write` | — | DB |
| `PUT` | `/api/v1/users/{user_id}/roles` | Replace user role assignments | `roles:write` | — | DB |
| `GET` | `/api/v1/roles` | List all roles and permissions | `roles:read` | — | DB |
| `POST` | `/api/v1/roles` | Create custom role | `roles:write` | — | DB |
| `PATCH` | `/api/v1/roles/{role_id}` | Update role description / permissions | `roles:write` | — | DB |
| `GET` | `/api/v1/permissions` | List all defined permissions | `roles:read` | — | DB |
| `GET` | `/api/v1/cameras` | List cameras | `cameras:read` | `status`, `limit`, `offset` | DB |
| `GET` | `/api/v1/cameras/{camera_identifier}` | Single camera detail (by numeric ID or `camera_id`) | `cameras:read` | — | DB |
| `POST` | `/api/v1/cameras` | Register camera (sanitizes config JSON) | `cameras:write` | — | DB |
| `PATCH` | `/api/v1/cameras/{camera_identifier}` | Update camera metadata/config | `cameras:write` | — | DB |
| `GET` | `/api/v1/cameras/{camera_identifier}/health` | Technical Plan `CameraHealth` (`bridge_status.json` or DB) | `cameras:read` | — | Optional `bridge_status.json` |
| `GET` | `/api/v1/vms/health` | VMS adapter health (`is_mock` flagged explicitly) | `vms:read` | — | Mock / Deferred VMS |
| `GET` | `/api/v1/vms/cameras` | VMS camera/stream/recording inventory (`503` if disconnected) | `vms:read` | — | Mock / Deferred VMS |
| `POST` | `/api/v1/observations` | Ingest `TrackingObservation` (strips `appearance_feature`) | `observations:write` | — | DB |
| `GET` | `/api/v1/observations` | List tracking observations | `observations:read` | `camera_id`, `track_segment_id`, `tracker_epoch`, `limit`, `offset` | DB |
| `POST` | `/api/v1/observations/sync-bridge` | Non-blocking sync from `bridge_status.json` + `events.sqlite3` | `observations:write` + `events:write` | — | Local bridge files |
| `GET` | `/api/v1/tracks` | List camera/epoch-scoped track segments | `tracks:read` | `camera_id`, `tracker_epoch`, `limit`, `offset` | DB |
| `GET` | `/api/v1/tracks/{track_identifier}` | Single track segment detail | `tracks:read` | — | DB |
| `POST` | `/api/v1/events` | Idempotent `RuleEvent` ingestion (`201` new / `200` replay) | `events:write` | — | DB + Outbox |
| `GET` | `/api/v1/events` | List events (filtered by `allowed_sites`) | `events:read` | `site_id`, `camera_id`, `event_type`, `review_state`, `zone_id`, `created_after`, `created_before`, `limit`, `offset` | DB |
| `GET` | `/api/v1/events/export` | Audited event metadata export (`Admin` / `Exporter`; site-scoped) | `events:export` | `site_id`, `camera_id`, `event_type`, `review_state`, `zone_id`, `created_after`, `created_before`, `limit` | DB |
| `GET` | `/api/v1/events/{event_identifier}` | Single event detail (site-scoped) | `events:read` | — | DB |
| `GET` | `/api/v1/events/{event_identifier}/timeline` | Full review context: event + segment + reviews + evidence* (site-scoped) | `events:read` (*evidence requires `evidence:read`) | — | DB |
| `POST` | `/api/v1/cases` | Create investigation case scoped to `site_id` with optional `event_ids` | `cases:write` | — | DB |
| `GET` | `/api/v1/cases` | List permitted cases (filtered by `allowed_sites`) | `cases:read` | `site_id`, `status`, `priority`, `assigned_to_id`, `limit`, `offset` | DB |
| `GET` | `/api/v1/cases/{case_identifier}` | Single case detail with linked `event_ids` (site-scoped) | `cases:read` | — | DB |
| `PATCH` | `/api/v1/cases/{case_identifier}` | Update case title, description, status, priority, assignee | `cases:write` | — | DB |
| `POST` | `/api/v1/cases/{case_identifier}/events/{event_identifier}` | Link event to case (enforces same-site isolation) | `cases:write` | — | DB |
| `POST` | `/api/v1/events/{event_identifier}/review` | Submit human review decision (`pending`/`confirmed`/`rejected`/`uncertain`; site-scoped) | `events:review` | — | DB + Outbox |
| `GET` | `/api/v1/reviews` | List review records | `events:read` | `event_id`, `reviewer_id`, `limit`, `offset` | DB |
| `GET` | `/api/v1/reviews/{review_id}` | Single review record | `events:read` | — | DB |
| `GET` | `/api/v1/events/{event_identifier}/evidence` | List evidence references for an event (audited; site-scoped) | `evidence:read` | — | DB + Storage adapter |
| `GET` | `/api/v1/evidence/{evidence_identifier}` | Resolve single evidence metadata (audited; checks expiry & site scope) | `evidence:read` | — | DB + Storage adapter |
| `POST` | `/api/v1/evidence/metadata` | Register evidence metadata (path-validated) | `evidence:write` | — | DB + Storage adapter |
| `GET` | `/api/v1/audit-logs` | Read append-only audit logs | `audit:read` | `actor_id`, `action`, `resource_type`, `result`, `limit`, `offset` | DB |
| `GET` | `/api/v1/outbox` | Inspect outbox delivery queue (`failed`/`dead_letter` visibility) | `system:manage` | `status`, `limit`, `offset` | DB |
| `POST` | `/api/v1/outbox/{outbox_id}/replay` | Auditable replay of `failed`/`dead_letter` outbox row | `system:manage` | — | DB |

**Deferred / Planned (Not Yet Implemented):**
- `GET /api/v1/auth/sso/callback` — Deferred until a live external OIDC Identity Provider is connected.
- Binary signed video clip streaming proxy — Deferred until authorized VMS/NVR or object-storage clip archive is integrated.

---

## 2. Working Integration Examples (Exact Schemas)

Assume `BASE=http://127.0.0.1:8000/api/v1`.

### A. Login
```bash
curl -sS -X POST "$BASE/auth/login" \
  -H "Content-Type: application/json" \
  -d '{"username":"dev_admin","password":"DevAdminPass123!"}'
```
Representative response (`200 OK`):
```json
{
  "access_token": "<jwt-access-token>",
  "refresh_token": "<jwt-refresh-token>",
  "token_type": "bearer",
  "expires_in_seconds": 900,
  "mfa_verified": false
}
```

### B. Authenticated Camera List
```bash
curl -sS "$BASE/cameras?limit=20&offset=0" \
  -H "Authorization: Bearer $ACCESS_TOKEN"
```
Representative response (`200 OK`):
```json
{
  "items": [
    {
      "id": 1,
      "camera_id": "CAM_01",
      "name": "Lobby Wide",
      "location": "Main Lobby",
      "status": "online",
      "configuration": {},
      "clock_sync_verified": false,
      "clock_uncertainty_ms": null,
      "created_at": "2026-12-21T20:00:00+00:00",
      "updated_at": "2026-12-21T20:00:00+00:00"
    }
  ],
  "total": 1,
  "limit": 20,
  "offset": 0
}
```

### C. Camera Health (`CameraHealth` Contract)
```bash
curl -sS "$BASE/cameras/CAM_01/health" \
  -H "Authorization: Bearer $ACCESS_TOKEN"
```
Representative response (`200 OK`):
```json
{
  "camera_id": "CAM_01",
  "status": "online",
  "state": "online",
  "source": "bridge_status.json",
  "last_frame_at": "2026-12-21T20:00:05+00:00",
  "updated_at": "2026-12-21T20:00:06+00:00",
  "gap_intervals": [],
  "tracker_epoch": 1,
  "bridge_snapshot_fresh": true,
  "bridge_snapshot_age_seconds": 0.4,
  "clock_sync_verified": false,
  "clock_alignment_method": "host_wall_clock_unverified",
  "clock_uncertainty_ms": null,
  "health": {}
}
```

### D. Event List (with Site & Time-Range Filters)
```bash
curl -sS "$BASE/events?site_id=hq&review_state=pending&limit=20&offset=0" \
  -H "Authorization: Bearer $ACCESS_TOKEN"
```
Representative response (`200 OK`):
```json
{
  "items": [
    {
      "schema_version": "1.0",
      "id": 1,
      "event_id": "evt-zone_dwell-8a1f3c9d0b2e4a71",
      "event_type": "zone_dwell",
      "rule_id": "zone_dwell",
      "rule_version": "1.0.0",
      "site_id": "hq",
      "camera_id": "CAM_01",
      "zone_id": "entry_zone",
      "segment_id": "CAM_01:E1:L4",
      "observed_interval": {"start_sec": 12.5, "end_sec": 18.0, "duration_sec": 5.5},
      "confirmed_intervals": [],
      "missing_intervals": [],
      "uncertain_boundaries": false,
      "duration_sec": 5.5,
      "event_confidence": null,
      "quality_state": "valid",
      "clock_uncertainty_ms": 50.0,
      "coverage_gaps": [],
      "related_candidate_links": [],
      "detection_source": "rule_engine",
      "event_status": "active",
      "severity": "review",
      "description": "",
      "review_state": "pending",
      "identity_verified": false,
      "metadata": {},
      "source_created_at": null,
      "created_at": "2026-12-21T20:01:00+00:00",
      "updated_at": "2026-12-21T20:01:00+00:00"
    }
  ],
  "total": 1,
  "limit": 20,
  "offset": 0
}
```

### E. Track Segment List
```bash
curl -sS "$BASE/tracks?camera_id=CAM_01&tracker_epoch=1&limit=20&offset=0" \
  -H "Authorization: Bearer $ACCESS_TOKEN"
```

### F. Submit Human Review Decision
```bash
curl -sS -X POST "$BASE/events/evt-zone_dwell-8a1f3c9d0b2e4a71/review" \
  -H "Authorization: Bearer $REVIEWER_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"review_state":"confirmed","note":"Verified clip overlap in entry zone"}'
```
Representative response (`201 Created`):
```json
{
  "id": 1,
  "event_id": "evt-zone_dwell-8a1f3c9d0b2e4a71",
  "reviewer_id": 3,
  "reviewer_username": "reviewer_user",
  "previous_state": "pending",
  "new_state": "confirmed",
  "note": "Verified clip overlap in entry zone",
  "identity_verified_set": null,
  "reviewed_at": "2026-12-21T20:02:00+00:00"
}
```

### G. Evidence Reference Resolution (Available vs. Unavailable)
```bash
curl -sS "$BASE/evidence/evd-1234567890abcdef" \
  -H "Authorization: Bearer $REVIEWER_TOKEN"
```
Representative unavailable response (`200 OK`, never fabricates a URL):
```json
{
  "id": 2,
  "evidence_id": "evd-1234567890abcdef",
  "event_id": "evt-zone_dwell-8a1f3c9d0b2e4a71",
  "camera_id": "CAM_01",
  "status": "unavailable",
  "available": false,
  "clip_interval": {"start_sec": 10.5, "end_sec": 20.0, "duration_sec": 9.5},
  "content_type": "video/mp4",
  "expires_at": null,
  "playback_reference": null,
  "unavailability_reason": "no_recording_available",
  "metadata": {},
  "created_at": "2026-12-21T20:01:00+00:00"
}
```

### H. Audit Logs (Admin Only) & Event Export (`Admin` / `Exporter`)
```bash
curl -sS "$BASE/audit-logs?action=event.review&limit=20&offset=0" \
  -H "Authorization: Bearer $ADMIN_TOKEN"

curl -sS "$BASE/events/export?site_id=hq&limit=100" \
  -H "Authorization: Bearer $EXPORTER_TOKEN"
```

### I. Create & Retrieve a Site-Scoped Case
```bash
curl -sS -X POST "$BASE/cases" \
  -H "Authorization: Bearer $REVIEWER_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Entry Zone Dwell Investigation",
    "description": "Linked from Person 2 dwell event",
    "site_id": "hq",
    "priority": "high",
    "event_ids": ["evt-zone_dwell-8a1f3c9d0b2e4a71"]
  }'

curl -sS "$BASE/cases?site_id=hq&status=open&limit=20&offset=0" \
  -H "Authorization: Bearer $REVIEWER_TOKEN"
```
Representative creation response (`201 Created`):
```json
{
  "id": 1,
  "case_id": "case-4f2a8c1b9e03d712",
  "title": "Entry Zone Dwell Investigation",
  "description": "Linked from Person 2 dwell event",
  "site_id": "hq",
  "status": "open",
  "priority": "high",
  "assigned_to_id": null,
  "created_by_id": 3,
  "event_ids": ["evt-zone_dwell-8a1f3c9d0b2e4a71"],
  "metadata": {},
  "created_at": "2026-12-21T20:03:00+00:00",
  "updated_at": "2026-12-21T20:03:00+00:00"
}
```
*(If a non-admin user has `allowed_sites` restricted to `["site_a"]`, requesting a case or event in `site_b` returns `403` with `error.code == "site_access_denied"`.)*
