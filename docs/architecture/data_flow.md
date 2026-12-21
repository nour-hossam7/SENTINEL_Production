# SENTINEL Production — End-to-End Data Flow (Person 1 → Person 2 → Person 3)

This document traces the verified 16-stage data pipeline from camera/video input through Person 1 (CV & Video Ingestion), Person 2 (Multi-Camera Tracking & Event Intelligence), and Person 3 (Backend, Database, Cases, Outbox & Audit).

```mermaid
flowchart LR
  S1["1. Video / Stream Source"] --> S2["2. CameraCaptureWorker\n(bounded queue)"]
  S2 --> S3["3. CameraProcessingWorker"]
  S3 --> S4["4. YOLO11n Detection"]
  S4 --> S5["5. ByteTrack (lap)"]
  S5 --> S6["6. TrackingObservation"]
  S6 --> S7["7. Cross-Camera Association"]
  S6 --> S8["8. ObservationSegment"]
  S6 --> S9["9. RuleEngine\n(Dwell / Occupancy)"]
  S9 --> S10["10. RuleEvent\n(evt-<rule>-<16hex>)"]
  S9 --> S11["11. EvidenceRef"]
  S6 -. HTTP / sync-bridge .-> S12["12. FastAPI /api/v1"]
  S10 -. HTTP / sync-bridge .-> S12
  S11 -. HTTP / sync-bridge .-> S12
  S12 --> S13["13. PostgreSQL / SQLAlchemy"]
  S13 --> S14["14. Transactional Outbox"]
  S13 --> S15["15. Cases, Reviews & AuditLog"]
  S13 --> S16["16. Authenticated /api/v1 Retrieval\n(Person 4 Consumer)"]
```

## Stage-by-Stage Verification Table

| Stage | Producer → Consumer | File / Module | Output Contract | Timestamp & Idempotency Semantics | Verification |
|---|---|---|---|---|---|
| 1–2 | Media / RTSP / Webcam → `CameraCaptureWorker` | `video_processing/capture.py` | `FramePacket` | `capture_timestamp` (wall), `arrival_monotonic`, optional `media_timestamp` (`CAP_PROP_POS_MSEC`), `stream_epoch` increments on reconnect/jump | `tests/test_video_processing.py` |
| 3 | `CameraCaptureWorker` → `CameraProcessingWorker` | `video_processing/processing.py` | `FrameProcessingResult` | Per-camera FIFO bounded result queue; tracks `queue_delay_seconds` and `processing_latency_seconds` | `tests/test_live_bridge_processing.py` |
| 4–5 | `YoloTracker` (YOLO11n → ByteTrack + `lap`) | `citic_core.py` | `{"id", "box", "conf"}` | Local camera-scoped IDs only; empty-update recovery on inference error; reset on reconnect epoch | `tests/test_yolo_tracker.py` |
| 6 | `citic_core.py` / `live_bridge.py` → Person 2 & Person 3 | `multi_camera_intelligence/metadata.py` | `TrackingObservation` | Validated by `validate_observation_contract()`; `appearance_feature` ephemeral in memory only | `tests/test_person1_person2_complete.py`, `backend/tests/test_p1_p2_p3_full_integration.py` |
| 7–8 | `associate_track_segments` / `summarize_tracklets` | `multi_camera_intelligence/association.py` | `ObservationSegment` & candidate links | Outcomes `confirmed`/`rejected`/`uncertain`; unlinked preserved; `identity_verified=False` | `tests/test_person2_intelligence.py` |
| 9–11 | `RuleEngine` (`ZoneDwellRule`, `AggregateOccupancyRule`) | `multi_camera_intelligence/rules.py` | `RuleEvent` + `EvidenceRef` | Deterministic SHA-256 `evt-<rule_id>-<16hex>`; `EvidenceRef.status="unavailable"` when no real locator exists | `tests/test_person2_intelligence.py` |
| 12–13 | FastAPI `/api/v1/observations`, `/api/v1/events`, `/observations/sync-bridge` | `backend/app/services/ingestion_service.py` | `TrackingObservationRecord`, `TrackSegmentRecord`, `EventRecord`, `EvidenceRecord` | Strips `appearance_feature`; forces `identity_verified=False`; unique `event_id` returns `201` created vs `200` idempotent replay | `backend/tests/test_events_and_p1_p2_integration.py`, `test_p1_p2_p3_full_integration.py` |
| 14 | `IngestionService` / `ReviewService` → `OutboxProcessor` / `OutboxWorker` | `backend/app/services/outbox_service.py`, `workers/outbox_worker.py` | `OutboxEvent` | Committed atomically in same DB transaction; exponential backoff; `dead_letter`; admin replay | `backend/tests/test_audit_and_outbox.py`, `test_person4_handover_contracts.py` |
| 15 | `/api/v1/cases`, `/api/v1/events/{id}/review`, `AuditService` | `backend/app/api/v1/endpoints/cases.py`, `services/review_service.py`, `services/audit_service.py` | `CaseRecord`, `ReviewRecord`, append-only `AuditLog` | Site-scoped authorization (`enforce_site_access`); ORM blocks `AuditLog` UPDATE/DELETE | `backend/tests/test_p1_p2_p3_full_integration.py`, `test_audit_and_outbox.py` |
| 16 | FastAPI `/api/v1/*` → Person 4 Frontend / Assistant | `backend/app/api/v1/router.py` | Paginated JSON DTOs & OpenAPI 3.1 | Deny-by-default Bearer JWT + RBAC + site scope + `X-Request-ID` | `backend/tests/test_api_smoke.py`, `test_person4_handover_contracts.py` |
