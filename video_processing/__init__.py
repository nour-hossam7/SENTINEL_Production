"""Video ingestion primitives used by the local SENTINEL bridge."""

from .capture import (
    CameraCaptureWorker,
    CameraManager,
    DEFAULT_HEALTH_TTL_SECONDS,
    FramePacket,
    assess_health_freshness,
)

__all__ = [
    "CameraCaptureWorker",
    "CameraManager",
    "DEFAULT_HEALTH_TTL_SECONDS",
    "FramePacket",
    "assess_health_freshness",
]
