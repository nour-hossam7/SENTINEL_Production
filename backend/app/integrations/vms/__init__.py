"""Provider-independent Video Management System (VMS) integration layer."""
from .base import (
    VMSAdapter,
    VMSCameraInfo,
    VMSConnectionError,
    VMSHealth,
    VMSNotConfiguredError,
    VMSPlaybackRef,
    VMSRecordingMetadata,
    VMSStreamMetadata,
)
from .factory import create_vms_adapter
from .mock_adapter import MockVMSAdapter

__all__ = [
    "MockVMSAdapter",
    "VMSAdapter",
    "VMSCameraInfo",
    "VMSConnectionError",
    "VMSHealth",
    "VMSNotConfiguredError",
    "VMSPlaybackRef",
    "VMSRecordingMetadata",
    "VMSStreamMetadata",
    "create_vms_adapter",
]
