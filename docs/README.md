# SENTINEL Production — Documentation Index

This index is the authoritative entry point for SENTINEL Production documentation across **Person 1 (CV & Video)**, **Person 2 (Multi-Camera Tracking & Event Intelligence)**, and **Person 3 (Backend, Database, VMS & Security)**.

> **Person 4 Starting Point:** Start with [Person 4 Backend Handover](handover/PERSON_4_BACKEND_HANDOVER.md), then review [API Integration Examples](handover/API_INTEGRATION_EXAMPLES.md) and [Database Integration Guide](handover/DATABASE_INTEGRATION_GUIDE.md). **Person 4 has not started** and is not implemented in this repository.

## 1. Handover & Integration (Start Here for Person 4)
- [Person 4 Backend Handover](handover/PERSON_4_BACKEND_HANDOVER.md) — Startup, env setup, migrations, dev user bootstrap, auth/JWT/MFA flow, RBAC & site scoping, cameras, events, cases, reviews, evidence, pagination, assistant boundary, and OpenAPI.
- [API Integration Examples & Catalog](handover/API_INTEGRATION_EXAMPLES.md) — Complete `/api/v1` endpoint catalog (`49` paths / `59` operations) with curl commands and exact response payloads.
- [Database Integration Guide](handover/DATABASE_INTEGRATION_GUIDE.md) — ER diagram, 17 normalized tables, enums, state transitions, and migration commands.
- [P1 → P2 → P3 Integration Contracts](integrations/p1_p2_p3_contracts.md) & [API & Downstream Contract](api/api_contract.md) — Stable `TrackingObservation`, `ObservationSegment`, `RuleEvent`, `EvidenceRef`, `CameraHealth`, and REST API v1 contracts.

## 2. Architecture, Security & Operations
- [System Architecture (P1/P2/P3 Boundary)](architecture/system_architecture.md)
- [Backend Architecture (Person 3)](architecture/backend_architecture.md)
- [End-to-End Data Flow (P1 → P2 → P3 → P4 Boundary)](architecture/data_flow.md)
- [Database Schema](database/schema.md) & [Alembic Migrations Guide](database/migrations.md)
- [Authentication, RBAC, MFA & OIDC SSO](security/authentication_and_authorization.md)
- [Data Governance, Retention & Privacy Boundary](security/data_governance.md)
- [VMS Integration Layer](integrations/vms_integration.md)
- [PostgreSQL Backup & Recovery](operations/backup_and_recovery.md)
- [Camera Health Contract](operations/camera_health.md)
- [Video Ingestion Configuration](guides/video_ingestion.md)
- [Installation, Validation & Evaluation Guide](guides/installation_and_testing.md)
- [Testing Guide](guides/testing_guide.md) & [Troubleshooting](guides/troubleshooting.md)

## 3. Audits, Traceability & Release Readiness
- [Release Readiness & Manifest](RELEASE_READINESS.md)
- [Final Repository Audit (Stages A–F)](audit/FINAL_REPOSITORY_AUDIT.md)
- [Repository Cleanup Report](audit/REPOSITORY_CLEANUP_REPORT.md)
- [Requirements Traceability Matrix](audit/REQUIREMENTS_TRACEABILITY_MATRIX.md)
- [Final Validation Report](audit/FINAL_VALIDATION_REPORT.md)

## 4. Subsystem Reports & Historical Records
- **Person 3 (Current):** [Person 3 Backend Implementation](PERSON_3_BACKEND_IMPLEMENTATION.md), [Person 3 Validation Report](PERSON_3_VALIDATION_REPORT.md), [Person 3 Final Report](PERSON_3_FINAL_REPORT.md), [Person 3 Final Verification Audit](PERSON_3_FINAL_VERIFICATION_AUDIT.md).
- **Person 1 & Person 2 (Current):** [Person 1 & Person 2 Final Git Audit](PERSON_1_PERSON_2_FINAL_GIT_AUDIT.md), [Person 1 Validation Report](PERSON_1_VALIDATION_REPORT.md), [Person 2 Evaluation Report](PERSON_2_EVALUATION_REPORT.md).
- **Historical / Reference Records (Preserved for History):** [SENTINEL Complete Project Guide (V1 walkthrough)](SENTINEL_COMPLETE_PROJECT_GUIDE.md), [Version History](development/version_history.md), [Validation (Historical)](operations/validation.md), [Validation V1 (Historical)](operations/validation_v1.md).
