"""Video ingestion and Person 1 evaluation primitives used by SENTINEL."""

from .capture import (
    CameraCaptureWorker,
    CameraManager,
    DEFAULT_HEALTH_TTL_SECONDS,
    FramePacket,
    assess_health_freshness,
)
from .evaluation import (
    compute_file_sha256,
    evaluate_detections,
    evaluate_single_camera_tracking,
    load_annotations_auto,
    load_coco_person_annotations,
    load_mot2d_annotations,
)

__all__ = [
    "CameraCaptureWorker",
    "CameraManager",
    "DEFAULT_HEALTH_TTL_SECONDS",
    "FramePacket",
    "assess_health_freshness",
    "compute_file_sha256",
    "evaluate_detections",
    "evaluate_single_camera_tracking",
    "load_annotations_auto",
    "load_coco_person_annotations",
    "load_mot2d_annotations",
]
