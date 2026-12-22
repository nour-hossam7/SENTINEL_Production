"""Camera registry, CameraHealth, and VMS metadata schemas."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class CameraCreate(BaseModel):
    camera_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_.:-]+$")
    site_id: str = Field(default="default", min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=200)
    location: Optional[str] = Field(default=None, max_length=255)
    status: str = Field(default="offline", max_length=32)
    configuration: dict[str, Any] = Field(default_factory=dict)
    clock_sync_verified: bool = False
    clock_uncertainty_ms: Optional[float] = Field(default=None, ge=0.0)


class CameraUpdate(BaseModel):
    site_id: Optional[str] = Field(default=None, min_length=1, max_length=128)
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    location: Optional[str] = Field(default=None, max_length=255)
    status: Optional[str] = Field(default=None, max_length=32)
    configuration: Optional[dict[str, Any]] = None
    clock_sync_verified: Optional[bool] = None
    clock_uncertainty_ms: Optional[float] = Field(default=None, ge=0.0)


class CameraRead(BaseModel):
    id: int
    camera_id: str
    site_id: str = "default"
    name: str
    location: Optional[str] = None
    status: str
    configuration: dict[str, Any]
    clock_sync_verified: bool
    clock_uncertainty_ms: Optional[float] = None
    created_at: datetime
    updated_at: datetime


class CameraHealthRead(BaseModel):
    """Preserves Person 1 & Technical Plan CameraHealth contract and clock-sync honesty semantics."""

    camera_id: str
    status: str
    state: str
    source: str
    last_frame_at: Optional[str] = None
    updated_at: Optional[str] = None
    gap_intervals: list[dict[str, Any]] = Field(default_factory=list)
    tracker_epoch: Optional[int] = None
    bridge_snapshot_fresh: Optional[bool] = None
    bridge_snapshot_age_seconds: Optional[float] = None
    clock_sync_verified: bool = False
    clock_alignment_method: str = "host_wall_clock_unverified"
    clock_uncertainty_ms: Optional[float] = None
    health: dict[str, Any] = Field(default_factory=dict)


class VMSHealthRead(BaseModel):
    adapter: str
    is_mock: bool
    connected: bool
    status: str
    camera_count: int
    message: str


class VMSCameraRead(BaseModel):
    vms_camera_id: str
    name: str
    location: Optional[str] = None
    online: bool
    stream_profile: dict[str, Any] = Field(default_factory=dict)
    recordings_available: bool = False
