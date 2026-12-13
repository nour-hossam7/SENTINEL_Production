"""Video ingestion primitives used by the local SENTINEL bridge."""

from .capture import CameraCaptureWorker, CameraManager, FramePacket

__all__ = ["CameraCaptureWorker", "CameraManager", "FramePacket"]
