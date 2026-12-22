# SOP-SEC-002: Evidence Verification, Coverage Gaps and Camera Clock Synchronization

## 1. Camera Health and Stale Telemetry Verification
Operators must monitor `CameraHealth` snapshots continuously through the Operations Dashboard. A camera feed is considered healthy only when its status is `online`, its bridge snapshot is fresh (`bridge_snapshot_fresh: true`), and its frame rate and processing latency remain within pilot limits. When `bridge_snapshot_fresh` is `false` or a camera status is `offline` or `degraded`, operators must display the affected time window visibly, treat downstream analytics during that interval as partial, and fall back to direct VMS monitoring while the capture worker automatically retries with bounded backoff.

## 2. Handling Camera Disconnections and Coverage Gaps
Each camera runs inside an isolated capture worker so a single camera failure never stops other cameras. When a feed disconnects, stalls, or drops stale frames under queue backpressure, SENTINEL records an explicit coverage gap (`start_timestamp`, `end_timestamp`, `duration_seconds`, and `gap_type`) and increments `tracker_epoch` upon reconnection. Track IDs created after a reconnection belong to a new tracker epoch and must never be assumed to be the same person as the same numeric ID from an earlier epoch.

## 3. Clock Synchronization and Cross-Camera Time Uncertainty
Cross-camera timeline comparisons depend on verified clock alignment. By default, `clock_sync_verified` is `false` (`clock_alignment_method: host_wall_clock_unverified`). When `clock_sync_verified` is `false` or `clock_uncertainty_ms` exceeds pilot tolerance, reviewers must NOT synchronize playback across cameras as exact real-time evidence or force cross-camera handoff decisions without manual VMS timestamp inspection. Single-camera review remains permitted while cross-camera timing is unverified.

## 4. Short-Lived Evidence References and Unavailable Clips
SENTINEL stores source video in the Video Management System (VMS) and exposes opaque, short-lived `EvidenceRef` identifiers rather than raw filesystem paths. Authorization is rechecked on every evidence access and logged to append-only `audit_logs`. If a clip status is `unavailable`, `pending`, or `expired` (`expires_at <= now` UTC), the reviewer must record the missing recording state in the case timeline and must never fabricate or bypass playback links.
