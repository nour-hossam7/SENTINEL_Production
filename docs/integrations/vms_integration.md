# SENTINEL Production — VMS Integration Layer (Person 3)

## 1. Architecture & Isolation

The VMS integration layer lives under `backend/app/integrations/vms/` and is strictly decoupled from Person 1's `video_processing/` capture threads.

- **`VMSAdapter` (`base.py`):** Provider-independent abstract interface supporting:
  - `connect()` / `disconnect()`
  - `list_cameras()` / `get_camera(vms_camera_id)`
  - `get_stream_metadata(vms_camera_id)` (non-secret handles only; never plaintext RTSP credentials)
  - `list_recordings(vms_camera_id, start_at, end_at)`
  - `get_playback_reference(recording_id)` (explicitly reports `available=False` when media is absent; never fabricates URLs)
  - `check_health()`
- **`MockVMSAdapter` (`mock_adapter.py`):** Deterministic in-memory simulated VMS supporting normal operation, simulated connection failures (`set_fail_connect(True)`), disconnection handling, and unavailable recording checks.
- **`create_vms_adapter` (`factory.py`):** Configuration-driven adapter selector (`SENTINEL_VMS_ADAPTER`).

## 2. Honest Status: Mocked vs. Deferred Real Vendor Integration

| Component | Status | Notes |
|---|---|---|
| Provider-independent `VMSAdapter` interface & factory | **Implemented & Tested** | Enforces typed metadata and safe non-secret stream handles |
| `MockVMSAdapter` & `/api/v1/vms/*` endpoints | **Mocked / Simulated** | Tested via automated unit & API tests including disconnect and failure injection |
| Real vendor VMS / ONVIF / NVR adapters (Milestone, Genetec, ONVIF Profile S/G, etc.) | **Deferred — External Infrastructure Required** | Selecting any non-`mock` adapter returns `UnconfiguredVMSAdapter` (`status="unconfigured"`, raises `VMSNotConfiguredError` -> HTTP `503`). No vendor-specific protocol or NVR hardware has been integrated or verified. |

## 3. Configuration

```env
SENTINEL_VMS_ADAPTER=mock
SENTINEL_VMS_BASE_URL=
SENTINEL_VMS_TIMEOUT_SECONDS=5.0
```

When a real vendor VMS is eventually integrated, implement a dedicated subclass of `VMSAdapter`, register it in `backend/app/integrations/vms/factory.py`, keep all VMS credentials in environment variables or a secrets manager, enforce network timeouts, and validate against an authorized staging NVR before deployment.
