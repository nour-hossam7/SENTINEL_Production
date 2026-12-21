"""Deterministic MockVMSAdapter for software testing without real NVR/VMS hardware."""
from __future__ import annotations

from typing import Optional

from .base import (
    VMSAdapter,
    VMSCameraInfo,
    VMSConnectionError,
    VMSHealth,
    VMSPlaybackRef,
    VMSRecordingMetadata,
    VMSStreamMetadata,
)


class MockVMSAdapter(VMSAdapter):
    """In-memory simulated VMS adapter supporting failure injection and disconnect testing."""

    adapter_name = "mock"
    is_mock = True

    def __init__(
        self,
        *,
        cameras: Optional[list[VMSCameraInfo]] = None,
        streams: Optional[dict[str, VMSStreamMetadata]] = None,
        recordings: Optional[list[VMSRecordingMetadata]] = None,
        fail_connect: bool = False,
        timeout_seconds: float = 5.0,
    ):
        self.timeout_seconds = timeout_seconds
        self._fail_connect = fail_connect
        self._connected = False
        self._cameras: dict[str, VMSCameraInfo] = {}
        self._streams: dict[str, VMSStreamMetadata] = dict(streams or {})
        self._recordings: dict[str, VMSRecordingMetadata] = {}

        default_cameras = cameras if cameras is not None else [
            VMSCameraInfo(
                vms_camera_id="CAM_01",
                name="Hallway Wide (Mock VMS)",
                location="Main Corridor",
                online=True,
                vendor_metadata={"simulated": True},
            ),
            VMSCameraInfo(
                vms_camera_id="CAM_02",
                name="Lobby Entry (Mock VMS)",
                location="North Entrance",
                online=True,
                vendor_metadata={"simulated": True},
            ),
        ]
        for cam in default_cameras:
            self._cameras[cam.vms_camera_id] = cam
            if cam.vms_camera_id not in self._streams:
                self._streams[cam.vms_camera_id] = VMSStreamMetadata(
                    vms_camera_id=cam.vms_camera_id,
                    codec="h264",
                    width=1280,
                    height=720,
                    fps=25.0,
                    transport="rtsp",
                    stream_handle=f"mock-stream://{cam.vms_camera_id}",
                )

        default_recordings = recordings if recordings is not None else [
            VMSRecordingMetadata(
                recording_id="rec-mock-cam01-001",
                vms_camera_id="CAM_01",
                start_at="2026-12-21T10:00:00+00:00",
                end_at="2026-12-21T10:05:00+00:00",
                available=False,
                content_type="video/mp4",
            ),
        ]
        for rec in default_recordings:
            self._recordings[rec.recording_id] = rec

    def set_fail_connect(self, should_fail: bool) -> None:
        self._fail_connect = bool(should_fail)

    def _ensure_connected(self) -> None:
        if not self._connected:
            raise VMSConnectionError("Mock VMS adapter is not connected")

    def connect(self) -> bool:
        if self._fail_connect:
            self._connected = False
            raise VMSConnectionError("Simulated VMS connection failure")
        self._connected = True
        return True

    def disconnect(self) -> None:
        self._connected = False

    def list_cameras(self) -> list[VMSCameraInfo]:
        self._ensure_connected()
        return list(self._cameras.values())

    def get_camera(self, vms_camera_id: str) -> Optional[VMSCameraInfo]:
        self._ensure_connected()
        return self._cameras.get(vms_camera_id)

    def get_stream_metadata(self, vms_camera_id: str) -> Optional[VMSStreamMetadata]:
        self._ensure_connected()
        return self._streams.get(vms_camera_id)

    def list_recordings(
        self,
        vms_camera_id: str,
        *,
        start_at: Optional[str] = None,
        end_at: Optional[str] = None,
    ) -> list[VMSRecordingMetadata]:
        self._ensure_connected()
        items = [r for r in self._recordings.values() if r.vms_camera_id == vms_camera_id]
        if start_at:
            items = [r for r in items if r.end_at >= start_at]
        if end_at:
            items = [r for r in items if r.start_at <= end_at]
        return items

    def get_playback_reference(self, recording_id: str) -> VMSPlaybackRef:
        self._ensure_connected()
        rec = self._recordings.get(recording_id)
        if rec is None:
            return VMSPlaybackRef(
                recording_id=recording_id,
                vms_camera_id="",
                available=False,
                playback_reference=None,
                reason="recording_not_found",
            )
        if not rec.available:
            return VMSPlaybackRef(
                recording_id=rec.recording_id,
                vms_camera_id=rec.vms_camera_id,
                available=False,
                playback_reference=None,
                reason="mock_media_unavailable",
            )
        return VMSPlaybackRef(
            recording_id=rec.recording_id,
            vms_camera_id=rec.vms_camera_id,
            available=True,
            playback_reference=f"mock-playback://{rec.vms_camera_id}/{rec.recording_id}",
            expires_at=None,
            reason=None,
        )

    def check_health(self) -> VMSHealth:
        return VMSHealth(
            adapter=self.adapter_name,
            is_mock=True,
            connected=self._connected,
            status="connected" if self._connected else "disconnected",
            camera_count=len(self._cameras) if self._connected else 0,
            message=(
                "Simulated Mock VMS adapter connected (not a real vendor NVR/VMS)"
                if self._connected
                else "Simulated Mock VMS adapter is disconnected"
            ),
        )
