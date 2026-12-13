# SENTINEL V1 — Changelog

- Version marker added; bundled CITIC recordings kept unmodified.
- Fixed mutating ambiguity check: all rival scores are evaluated on a frozen eligible set.
- Disallowed cross-camera simultaneous matches unless camera views are explicitly approved as overlapping.
- Added directed camera/room/door time-window constraints with strict JSON validation.
- Avoided arbitrary assumptions about world coordinate units: walking-speed threshold is only enforced if explicitly configured with known units.
- Added one-to-one predecessor/successor tracking constraints, track-ID reuse splitting and review-only explanation for restricted-room transitions.
- Added possible next-camera route hints (not probabilistic predictions).
- Added offset-aware multi-camera monitor, showing only aligned common recording windows.
- Added live_bridge for RTSP/local file ingestion, per-camera independent Ultralytics tracker, reconnection, read-only status snapshots, optional previews, and local SQLite events. No credentials or appearance vectors persisted to output.
- Added manual retention helper; expanded Streamlit UI to configure verified site rules and inspect live bridge status.
- Tests expanded from 8 to 16, including a complete synthetic room-event export test.

## Limits

Do not claim production hardening, actual camera compatibility, actual Re-ID performance, verified identity, authorization status, calibrated confidence, or cross-session immutable global IDs. All room security flags are review-only, not enforcement.
