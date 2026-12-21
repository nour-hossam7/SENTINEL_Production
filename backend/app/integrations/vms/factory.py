"""Configuration-driven VMS adapter factory."""
from __future__ import annotations

from typing import Optional

from ...core.config import Settings
from .base import (
    VMSAdapter,
    VMSCameraInfo,
    VMSHealth,
    VMSNotConfiguredError,
    VMSPlaybackRef,
    VMSRecordingMetadata,
    VMSStreamMetadata,
)
from .mock_adapter import MockVMSAdapter


class UnconfiguredVMSAdapter(VMSAdapter):
    """Explicit adapter placeholder when real vendor VMS infrastructure is not yet configured."""

    is_mock = False

    def __init__(self, adapter_name: str, reason: str):
        self.adapter_name = adapter_name
        self._reason = reason

    def connect(self) -> bool:
        raise VMSNotConfiguredError(self._reason)

    def disconnect(self) -> None:
        return None

    def list_cameras(self) -> list[VMSCameraInfo]:
        raise VMSNotConfiguredError(self._reason)

    def get_camera(self, vms_camera_id: str) -> Optional[VMSCameraInfo]:
        raise VMSNotConfiguredError(self._reason)

    def get_stream_metadata(self, vms_camera_id: str) -> Optional[VMSStreamMetadata]:
        raise VMSNotConfiguredError(self._reason)

    def list_recordings(
        self,
        vms_camera_id: str,
        *,
        start_at: Optional[str] = None,
        end_at: Optional[str] = None,
    ) -> list[VMSRecordingMetadata]:
        raise VMSNotConfiguredError(self._reason)

    def get_playback_reference(self, recording_id: str) -> VMSPlaybackRef:
        raise VMSNotConfiguredError(self._reason)

    def check_health(self) -> VMSHealth:
        return VMSHealth(
            adapter=self.adapter_name,
            is_mock=False,
            connected=False,
            status="unconfigured",
            camera_count=0,
            message=self._reason,
        )


def create_vms_adapter(settings: Settings) -> VMSAdapter:
    """Select VMS adapter from configuration without faking real vendor support."""
    selected = str(settings.vms_adapter or "mock").strip().lower()
    if selected == "mock":
        return MockVMSAdapter(timeout_seconds=settings.vms_timeout_seconds)
    return UnconfiguredVMSAdapter(
        adapter_name=selected,
        reason=(
            f"VMS adapter '{selected}' is not connected: real vendor VMS/ONVIF integration "
            "requires external NVR hardware, vendor SDK/credentials, and verification."
        ),
    )
