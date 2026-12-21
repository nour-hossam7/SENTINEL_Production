# Person 2 — Multi-Camera Tracking & Event Intelligence Evaluation Report

**Date:** 21 December 2026  
**Scope:** Cross-camera association, track continuity, clock-uncertainty and coverage-gap handling, versioned event rule engine (Zone Dwell & Aggregate Occupancy), event timeline metadata contracts (`ObservationSegment`, `RuleEvent`, `EvidenceRef`), and calibration/holdout evaluation.

---

## 1. Deliverables Implemented

| Deliverable | File(s) | Summary |
|---|---|---|
| **Multi-Camera Association Module** | [association.py](../multi_camera_intelligence/association.py) | Cross-camera candidate generation, monotonic appearance (`hsv`/`onnx`/`resnet18`/`cosine`) + temporal + topology + entry/exit zone + world-speed scoring, short/incomplete segment gating, explicit clock-uncertainty propagation (`max_clock_uncertainty_ms`), coverage-gap handoff awareness, frozen-snapshot ambiguity rejection, three-state outcomes (`confirmed`, `rejected`, `uncertain`), explicit `decision_threshold`/`decision_reason`/`transition_compatible`, unlinked segment preservation, and calibration-data threshold fitting (`calibrate_association_thresholds`). |
| **Event Detection & Rule Engine** | [rules.py](../multi_camera_intelligence/rules.py) | Versioned `ZoneDwellRule` (duration, debounce, cooldown, min confidence, exit detection, missing-observation gap interruption, coverage-gap reset) and `AggregateOccupancyRule` (single- and multi-camera overlapping-view counting distinguishing `observed_count` vs `inferred_count` and uncertainty ranges, explicit `partial`/`unavailable` marking during outages), plus `RuleEngine`, `deduplicate_events()`, and `merge_or_update_events()`. |
| **Event Timeline & Integration Metadata** | [metadata.py](../multi_camera_intelligence/metadata.py) | Technical Plan pp. 6–7 & Section 3.4/5 contracts: `TrackingObservation`, `validate_observation_contract()`, `ObservationSegment`, `RuleEvent`, `EvidenceRef` (frame-aware, never fabricating availability), `build_evidence_ref()`, `update_review_state()`, `utc_iso()`, and deterministic SHA-256 `make_idempotent_event_id()`. |
| **Evaluation Framework & CLI** | [evaluation.py](../multi_camera_intelligence/evaluation.py), [person2_evaluation.py](../tools/person2_evaluation.py) | Optimal bipartite `IDF1` (`lap.lapjv`), Complete-Journey Track Continuity, Association Precision/Recall/F1, False Merge Rate, Missed & Unlinked Segments, Event Precision/Recall/F1, Boundary Accuracy (`start`/`end` error & temporal IoU), Duplicate Event Rate, Coverage-Gap Violations, zero-leakage guard (`verify_no_split_leakage`), failure analysis, journey-clustered 95% bootstrap CIs, and JSON + Markdown reports. |
| **Pipeline Integration** | [citic_core.py](../citic_core.py), [live_bridge.py](../live_bridge.py) | Canonical `TrackingObservation` fields emitted end-to-end; `citic_core.link_tracks()` delegates to `associate_track_segments()` with real `recording_locators`; `run_analysis()` exports `rule_events.json`; `live_bridge.py` passes live `coverage_gaps`, `clock_uncertainty_ms`, sanitized `recording_locators`, and `association_result` into `RuleEngine` and publishes `candidate_outcomes` and `rule_events` in `bridge_status.json`. |
| **Automated Tests** | [test_person2_intelligence.py](../tests/test_person2_intelligence.py), [test_person1_person2_complete.py](../tests/test_person1_person2_complete.py) | Unit, regression, failure-injection, and full Person 1 -> Person 2 end-to-end integration tests. |

---

## 2. Calibration & Holdout Evaluation Results (Controlled Staged Benchmark)

Command executed:
```bash
.venv/bin/python tools/person2_evaluation.py --journeys 150 --seed 2026 --max-fmr 0.02
```

**Protocol (SENTINEL Technical Plan, pp. 6 & 12):**
- 150 staged 3-camera journeys (`CAM_A -> CAM_B -> CAM_C`) partitioned strictly 60% / 20% / 20% into `development` (90 journeys), `calibration` (30 journeys), and `holdout` (30 journeys) with explicit `verify_no_split_leakage()` enforcement.
- Includes partial-occlusion feature noise (20%), similar-clothing concurrent impostors (every 4th journey), camera clock jitter (`±100ms`, `clock_uncertainty_ms=200ms`), and temporary camera coverage gaps.
- Fixed a non-monotonic negative cosine-similarity bug in `compute_appearance_similarity()` (anti-correlated vectors now map monotonically to `0.0`, reducing spurious `appearance_only` uncertain candidates from `209` to `88`).
- Decision thresholds were tuned **only on `calibration`** targeting `false_merge_rate <= 0.02`, then frozen (`confirm_score_min=0.55`, `confirm_appearance_min=0.55`, `uncertain_score_min=0.40`) and scored **once** on `holdout` with 80-draw journey-clustered 95% bootstrap confidence intervals.

**Saved artifacts:** `outputs/person2/evaluation/person2_evaluation_20261221T153554Z.json` and `.md`

| Holdout Model | IDF1 (95% CI) | Complete-Journey Continuity (95% CI) | Assoc Prec | Assoc Rec | False Merge Rate (95% CI) | Missed Segments | Uncertain Candidates |
|---|---|---|---:|---:|---|---:|---:|
| **`no_link_baseline`** | `0.3793` `[0.3488, 0.4091]` | `0.00%` `[0.00%, 0.00%]` | `null` | `0.00%` | `0.00%` `[0.00%, 0.00%]` | 90 | 0 |
| **`appearance_only_baseline`** | `0.5259` `[0.4335, 0.5522]` | `6.67%` `[0.00%, 14.30%]` | `73.68%` | `23.33%` | `26.32%` `[11.10%, 44.65%]` | 62 | 88 |
| **`full_linker_locked`** | **`0.9793`** `[0.9522, 0.9996]` | **`93.33%`** `[85.11%, 100.0%]` | **`100.0%`** | **`96.67%`** | **`0.00%`** `[0.00%, 0.00%]` | **2** | 3 |

**Key Observations:**
- Adding temporal topology, simultaneous non-overlapping rejection, clock-uncertainty gating, and ambiguity margins raised holdout `IDF1` from `0.5259` (appearance-only) to `0.9793`, raised Association Precision from `73.68%` to `100.0%`, and eliminated all false merges (`26.32% -> 0.00%`).
- The 3 borderline pairs were classified as `uncertain` (held for human review, never merged), leaving 2 segments unlinked rather than risking false merges.

---

## 3. Event Detection & Rule Engine Evaluation

Evaluated `ZoneDwellRule` (`dwell=3.0s`, `debounce=0.5s`, `cooldown=10.0s`) and `AggregateOccupancyRule` (`threshold=3`) with an injected `2.0s` camera coverage gap during an in-progress zone visit:

| Metric / Check | Observed Result |
|---|---|
| Event Precision / Recall / F1 (`match_window_sec=2.0`) | **1.0000 / 1.0000 / 1.0000** (`TP=3, FP=0, FN=0`) |
| False alerts per camera-hour | **0.0000** |
| Duplicate Event Rate | **0.0000** (`0` duplicates) |
| Boundary Accuracy (`mean_start_error` / `mean_end_error` / `mean_temporal_iou`) | **0.000s / 0.000s / 1.0000** |
| Coverage-Gap Violations | **0** |
| Coverage gap interrupted zone dwell accumulation | **Verified (`true`)** — segment interrupted mid-dwell did not fire |
| Aggregate occupancy marked `unavailable` during gap | **Verified (`true`)** |
| Idempotent replay (duplicate observation ingestion) | **Verified (`true`)** — identical `event_id` set, zero duplicates |

---

## 4. Known Limitations & Deferred Real-World Validation

- **Implemented and software-tested:** Cross-camera candidate association, monotonic appearance scoring, temporal/topology/entry-exit/clock-uncertainty gating, three-state (`confirmed`/`rejected`/`uncertain`) decisions, unlinked segment preservation, versioned Zone Dwell and overlapping-camera Aggregate Occupancy rules, coverage-gap handling, event deduplication/updates, `TrackingObservation`/`ObservationSegment`/`RuleEvent`/`EvidenceRef` metadata contracts, calibration/holdout zero-leakage evaluation, and Person 1 → Person 2 integration.
- **Deferred real-world validation (awaiting pilot footage & vetted weights — not missing software):**
  - **Real-site cross-camera identity evaluation:** The quantitative `IDF1`, continuity, association precision/recall, false-merge, and event precision/recall numbers above come from the reproducible 150-journey controlled staged benchmark and do **not** establish real-world site accuracy. CITIC-MTMC ground truth provides floor `(x, y, z)` coordinates only (no per-camera bounding boxes or cross-camera tracklet identity labels), so real-footage `IDF1` and event accuracy require independently annotated pilot video (Technical Plan p. 12: 20–30 consenting volunteers, 2 independent reviewers).
  - **Production Re-ID validation:** Default HSV clothing histograms and ImageNet ResNet18 are non-ReID baselines (`is_person_reid_trained=False`); production pilots should calibrate thresholds on actual site footage using vetted local person-ReID ONNX weights.
- **Human review required:** All `confirmed` and `uncertain` links and all `RuleEvent` records remain reviewable hypotheses (`review_state="pending"`, `identity_verified=False`), not autonomous identity or access-control decisions.
