# Person 2 — Multi-Camera Tracking & Event Intelligence Evaluation Report

**Date:** 21 December 2026  
**Scope:** Cross-camera association, track continuity, clock-uncertainty and coverage-gap handling, versioned event rule engine (Zone Dwell & Aggregate Occupancy), event timeline metadata contracts (`ObservationSegment`, `RuleEvent`, `EvidenceRef`), and calibration/holdout evaluation.

---

## 1. Deliverables Implemented

| Deliverable | File(s) | Summary |
|---|---|---|
| **Multi-Camera Association Module** | [association.py](file:///C:/samawork/uni/nlp/project-nlp-cv/SENTINEL_Production/multi_camera_intelligence/association.py) | Cross-camera candidate generation, appearance (`hsv`/`onnx`/`resnet18`/`cosine`) + temporal + topology + world-speed scoring, explicit clock-uncertainty propagation (`max_clock_uncertainty_ms`), coverage-gap handoff awareness, frozen-snapshot ambiguity rejection, three-state outcomes (`confirmed`, `rejected`, `uncertain`), unlinked segment preservation, and calibration-data threshold fitting (`calibrate_association_thresholds`). |
| **Event Detection & Rule Engine** | [rules.py](file:///C:/samawork/uni/nlp/project-nlp-cv/SENTINEL_Production/multi_camera_intelligence/rules.py) | Versioned `ZoneDwellRule` (duration, debounce, cooldown, min confidence, coverage-gap reset) and `AggregateOccupancyRule` (active segment counts, explicit `coverage_state="unavailable"` during camera outages, threshold alerts), plus `RuleEngine` and `deduplicate_events()`. |
| **Event Timeline Metadata** | [metadata.py](file:///C:/samawork/uni/nlp/project-nlp-cv/SENTINEL_Production/multi_camera_intelligence/metadata.py) | Technical Plan pp. 6–7 contracts: `ObservationSegment`, `RuleEvent`, `EvidenceRef`, `build_evidence_ref()`, `utc_iso()`, and deterministic SHA-256 `make_idempotent_event_id()` preventing duplicate events across retries/replays. |
| **Evaluation Framework & CLI** | [evaluation.py](file:///C:/samawork/uni/nlp/project-nlp-cv/SENTINEL_Production/multi_camera_intelligence/evaluation.py), [person2_evaluation.py](file:///C:/samawork/uni/nlp/project-nlp-cv/SENTINEL_Production/tools/person2_evaluation.py) | Optimal bipartite `IDF1` (`lap.lapjv`), Complete-Journey Track Continuity, Journey Splits, False Merge Rate, Missed Segments, accepted-link coverage, Event Precision/Recall/F1, false alerts per camera-hour, journey-clustered 95% bootstrap CIs, and locked calibration → holdout comparison (`no_link` vs. `appearance_only` vs. `full`). |
| **Pipeline Integration** | [citic_core.py](file:///C:/samawork/uni/nlp/project-nlp-cv/SENTINEL_Production/citic_core.py), [live_bridge.py](file:///C:/samawork/uni/nlp/project-nlp-cv/SENTINEL_Production/live_bridge.py) | `citic_core.link_tracks()` delegates to `associate_track_segments()` (additive `outcome`, `clock_uncertainty_ms`, `coverage_gap_overlapping`, `evidence_refs`); `run_analysis()` exports `rule_events.json`; `live_bridge.py` passes live `coverage_gaps` + `clock_uncertainty_ms` and publishes `candidate_outcomes` and `rule_events` in `bridge_status.json`. |
| **Automated Tests** | [test_person2_intelligence.py](file:///C:/samawork/uni/nlp/project-nlp-cv/SENTINEL_Production/tests/test_person2_intelligence.py) | 12 focused tests covering all Person 2 behaviors, contracts, math, and core/bridge integration. |

---

## 2. Calibration & Holdout Evaluation Results (Controlled Staged Benchmark)

Command executed:
```powershell
.\.venv\Scripts\python.exe tools\person2_evaluation.py --journeys 150 --seed 2026 --max-fmr 0.02
```

**Protocol (SENTINEL Technical Plan, pp. 6 & 12):**
- 150 staged 3-camera journeys (`CAM_A → CAM_B → CAM_C`) partitioned cleanly 60% / 20% / 20% into `development` (90 journeys), `calibration` (30 journeys), and `holdout` (30 journeys) with zero cross-split leakage.
- Includes partial-occlusion feature noise (20%), similar-clothing concurrent impostors (every 4th journey), camera clock jitter (`±100ms`, `clock_uncertainty_ms=200ms`), and temporary camera coverage gaps.
- Decision thresholds were tuned **only on `calibration`** targeting `false_merge_rate <= 0.02`, then frozen (`confirm_score_min=0.55`, `confirm_appearance_min=0.55`, `uncertain_score_min=0.40`) and scored **once** on `holdout` with 80-draw journey-clustered 95% bootstrap confidence intervals.

**Saved artifact:** `outputs/person2/evaluation/person2_evaluation_20261221T112808Z.json`

| Holdout Model | IDF1 (95% CI) | Complete-Journey Continuity (95% CI) | False Merge Rate (95% CI) | Missed Segments | Uncertain Candidates |
|---|---|---|---|---:|---:|
| **`no_link_baseline`** | `0.3793` `[0.3488, 0.4091]` | `0.00%` `[0.00%, 0.00%]` | `0.00%` `[0.00%, 0.00%]` | 90 | 0 |
| **`appearance_only_baseline`** | `0.5259` `[0.4335, 0.5522]` | `6.67%` `[0.00%, 14.30%]` | `26.32%` `[11.10%, 44.65%]` | 62 | 209 |
| **`full_linker_locked`** | **`0.9793`** `[0.9522, 0.9996]` | **`93.33%`** `[85.11%, 100.0%]` | **`0.00%`** `[0.00%, 0.00%]` | **2** | 3 |

**Key Observations:**
- Adding temporal topology, simultaneous non-overlapping rejection, clock-uncertainty gating, and ambiguity margins raised holdout `IDF1` from `0.5259` (appearance-only) to `0.9793` and eliminated all false merges (`26.32% → 0.00%`).
- The 3 borderline pairs were classified as `uncertain` (never merged), leaving 2 segments unlinked rather than risking false merges.

---

## 3. Event Detection & Rule Engine Evaluation

Evaluated `ZoneDwellRule` (`dwell=3.0s`, `debounce=0.5s`, `cooldown=10.0s`) and `AggregateOccupancyRule` (`threshold=3`) with an injected `2.0s` camera coverage gap during an in-progress zone visit:

| Metric / Check | Observed Result |
|---|---|
| Event Precision / Recall / F1 (`match_window_sec=2.0`) | **1.0000 / 1.0000 / 1.0000** (`TP=3, FP=0, FN=0`) |
| False alerts per camera-hour | **0.0000** |
| Coverage gap interrupted zone dwell accumulation | **Verified (`true`)** — segment interrupted mid-dwell did not fire |
| Aggregate occupancy marked `unavailable` during gap | **Verified (`true`)** |
| Idempotent replay (duplicate observation ingestion) | **Verified (`true`)** — identical `event_id` set, zero duplicates |

---

## 4. Real CITIC Offline Operational Replay

Replayed saved CITIC run `runs/capture1_20261221_020218` (`HallWide`, `PF`, `PC`, 54 observations, 3 tracklets):
- Because persisted CITIC outputs intentionally omit raw appearance embeddings, `associate_track_segments()` confirmed **0** forced links and kept all 3 tracklets separate (`unlinked_segments: 3`).
- `RuleEngine` produced `1` review-only `aggregate_occupancy` `RuleEvent` across `49` occupancy timeline samples (`0` unavailable samples).

---

## 5. Known Limitations & Evidence Boundaries

- **Synthetic benchmark vs. real-site pilot:** The quantitative `IDF1`, continuity, false-merge, and event precision/recall numbers above come from the reproducible 150-journey staged benchmark. CITIC-MTMC ground truth provides floor `(x, y, z)` coordinates only (no per-camera bounding boxes or cross-camera tracklet identity labels), so real-footage `IDF1` / event accuracy requires independently annotated pilot video (Technical Plan p. 12: 20–30 consenting volunteers, 2 independent reviewers).
- **Appearance embeddings:** Default HSV clothing histograms are a fast non-ReID baseline; production pilots should calibrate thresholds on actual site footage with a vetted person-ReID embedding model if cross-camera linking is enabled.
- **Human review required:** All `confirmed` and `uncertain` links and all `RuleEvent` records remain reviewable hypotheses (`review_state="pending"`, `identity_verified=False`), not autonomous identity or access-control decisions.
