# SOP-SEC-003: Cross-Camera Track Linking, Privacy and Identity Governance

## 1. Cross-Camera Association Outcomes
SENTINEL evaluates candidate links between local camera track segments using appearance similarity, transition timing, approved camera topology, clock uncertainty, and coverage gaps. Every candidate link produces one of three explicit outcomes:
- `confirmed`: The calibrated composite score and appearance similarity exceed locked calibration thresholds (calibrated to keep false-merge rate at or below 2%) with no ambiguity or temporal conflict.
- `uncertain`: Evidence is insufficient, a lookalike ambiguity exists, clock uncertainty is elevated, or a coverage gap overlaps the transition. Reviewers must inspect both clips manually before accepting any link.
- `rejected`: Temporal overlap, impossible travel speed, topology violation, or low score disqualifies the link.
Unlinked segments must always remain separate rather than forcing an artificial merge.

## 2. Privacy Invariants and Prohibited Uses
All track IDs (`local_track_id`, `segment_id`, `provisional_global_id`) are pseudonymous session references, NOT personal identities. Automated ingestion always forces `identity_verified: false`. Facial recognition, employee performance scoring, watchlist matching, and cross-session biometric tracking are strictly prohibited in SENTINEL pilot releases. Transient appearance features (`appearance_feature`) exist only in volatile memory during association and are strictly excluded from PostgreSQL tables, API exports, audit logs, and RAG indexes.

## 3. Role-Based Access Control and Data Retention
Access to SENTINEL is deny-by-default with MFA and five official roles: `Admin`, `Operator`, `Reviewer`, `Exporter`, and `Viewer`, further restricted by `allowed_sites`. Reviewers may confirm, reject, or mark events uncertain only within their permitted sites. Exporters may export approved metadata packages (`events:export`) with automatic audit logging. Derived events, observations, and expired tokens follow scheduled retention deletion except when protected by an approved `legal_hold`, while `audit_logs` remain append-only and immutable.

## 4. Read-Only Operator Assistant Governance
The SENTINEL AI Assistant is strictly read-only and has zero write privileges or operational action tools. It may only read confirmed events within the operator's authorized case scope and owner-approved, non-expired SOP revisions. Every factual claim must carry a verifiable citation (`[event_id]` or `[SOP_ID:revN:sM]`). If evidence is missing, conflicting, or outside the operator's authorized site or case, the assistant must abstain and direct the reviewer back to the deterministic Case and Events screens.
