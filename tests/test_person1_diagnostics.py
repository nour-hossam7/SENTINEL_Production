from pathlib import Path

from tools.compare_trackers import _id_summary, _read_tracker_config
from tools.person1_detection_evaluation import percentile


ROOT = Path(__file__).resolve().parents[1]


def test_tracker_comparison_uses_project_tracker_configs():
    byte = _read_tracker_config(ROOT / "configs" / "custom_bytetrack.yaml")
    bot = _read_tracker_config(ROOT / "configs" / "custom_botsort.yaml")

    assert byte == {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.25,
        "track_low_thresh": 0.1,
        "new_track_thresh": 0.25,
        "track_buffer": 90,
        "match_thresh": 0.8,
        "fuse_score": True,
    }
    assert bot["tracker_type"] == "botsort"
    assert bot["with_reid"] is True
    assert bot["model"] == "models/yolo11n.pt"


def test_track_observation_summary_reports_gaps_without_identity_claims():
    summary = _id_summary({7: [1, 2, 6], 9: [4]})

    assert summary == [
        {
            "track_id": 7,
            "first_frame": 1,
            "last_frame": 6,
            "frames_detected": 3,
            "max_missing_frames_between_observations": 3,
        },
        {
            "track_id": 9,
            "first_frame": 4,
            "last_frame": 4,
            "frames_detected": 1,
            "max_missing_frames_between_observations": 0,
        },
    ]


def test_detection_confidence_percentile_handles_no_detections():
    assert percentile([], 50) is None
    assert percentile([0.2, 0.8], 50) == 0.5
