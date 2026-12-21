"""Person 2: Multi-Camera Tracking & Event Intelligence package."""

from .association import (
    AssociationConfig,
    associate_track_segments,
    calibrate_association_thresholds,
    compute_appearance_similarity,
)
from .evaluation import (
    evaluate_event_detection,
    evaluate_tracking_continuity,
    run_calibration_and_holdout_evaluation,
)
from .metadata import (
    EvidenceRef,
    ObservationSegment,
    RuleEvent,
    VALID_ASSOCIATION_OUTCOMES,
    VALID_EVIDENCE_STATUSES,
    VALID_QUALITY_STATES,
    VALID_REVIEW_STATES,
    build_evidence_ref,
    make_evidence_id,
    make_idempotent_event_id,
    utc_iso,
)
from .rules import (
    AggregateOccupancyRule,
    RuleEngine,
    ZoneDwellRule,
    deduplicate_events,
)

__all__ = [
    "AggregateOccupancyRule",
    "AssociationConfig",
    "EvidenceRef",
    "ObservationSegment",
    "RuleEngine",
    "RuleEvent",
    "VALID_ASSOCIATION_OUTCOMES",
    "VALID_EVIDENCE_STATUSES",
    "VALID_QUALITY_STATES",
    "VALID_REVIEW_STATES",
    "ZoneDwellRule",
    "associate_track_segments",
    "build_evidence_ref",
    "calibrate_association_thresholds",
    "compute_appearance_similarity",
    "deduplicate_events",
    "evaluate_event_detection",
    "evaluate_tracking_continuity",
    "make_evidence_id",
    "make_idempotent_event_id",
    "run_calibration_and_holdout_evaluation",
    "utc_iso",
]
