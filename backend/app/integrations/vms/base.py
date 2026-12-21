"""Provider-independent abstract VMS interface and typed metadata models.

Real vendor integrations (e.g., ONVIF, Milestone, Genetec) require authorized
vendor SDKs/credentials and remain deferred external integrations.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


class VMSConnectionError(RuntimeError):
    """Raised when a VMS backend cannot be reached or rejects a request."""


class VMSNotConfiguredError(RuntimeError):
    """Raised when an unconfigured real vendor adapter is invoked."""


@dataclass(frozen=True)
class VMSCameraInfo:
    vms_camera_id: str
    name: str
    location: Optional[str] = None
    online: bool = False
    vendor_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VMSStreamMetadata:
    vms_camera_id: str
    codec: str
    width: int
    height: int
    fps: float
    transport: str = "rtsp"
    # Stream URI must NEVER contain plaintext credentials; use redacted or env-backed handles.
    stream_handle: str = ""


@dataclass(frozen=True)
class VMSRecordingMetadata:
    recording_id: str
    vms_camera_id: str
    start_at: str
    end_at: str
    available: bool = False
    content_type: str = "video/mp4"


@dataclass(frozen=True)
class VMSPlaybackRef:
    recording_id: str
    vms_camera_id: str
    available: bool
    playback_reference: Optional[str] = None
    expires_at: Optional[str] = None
    reason: Optional[str] = None


@dataclass(frozen=True)
class VMSHealth:
    adapter: str
    is_mock: bool
    connected: bool
    status: str
    camera_count: int
    message: str


class VMSAdapter(ABC):
    """Abstract VMS contract isolated from Person 1 real-time capture loops."""

    adapter_name: str = "abstract"
    is_mock: bool = False

    @abstractmethod
    def connect(self) -> bool:
        """Establish a connection to the VMS endpoint."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the VMS connection cleanly."""

    @abstractmethod
    def list_cameras(self) -> list[VMSCameraInfo]:
        """Return camera inventory metadata."""

    @abstractmethod
    def get_camera(self, vms_camera_id: str) -> Optional[VMSCameraInfo]:
        """Return metadata for a single camera, or None if not found."""

    @abstractmethod
    def get_stream_metadata(self, vms_camera_id: str) -> Optional[VMSStreamMetadata]:
        """Return non-secret stream profile metadata."""

    @abstractmethod
    def list_recordings(
        self,
        vms_camera_id: str,
        *,
        start_at: Optional[str] = None,
        end_at: Optional[str] = None,
    ) -> list[VMSRecordingMetadata]:
        """Return recording segment metadata for a camera."""

    @abstractmethod
    def get_playback_reference(self, recording_id: str) -> VMSPlaybackRef:
        """Return a playback reference if supported and available; never fabricate URLs."""

    @abstractmethod
    def check_health(self) -> VMSHealth:
        """Report current VMS adapter connection health."""
