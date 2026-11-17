from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .models import SceneStatus


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must include a timezone (e.g. 2026-04-25T14:30:00Z)")
    return value


class CaptureMetadata(BaseModel):
    """Sent with each upload. lat/lon/captured_at/heading are covered by ``hash``; the rest is not."""

    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    captured_at: datetime
    heading: float = Field(ge=0, le=360)
    hash: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    altitude: float | None = None
    pitch: float | None = None
    roll: float | None = None
    yaw: float | None = None

    @field_validator("captured_at")
    @classmethod
    def _tz(cls, value: datetime) -> datetime:
        return _aware(value)


class CaptureOut(BaseModel):
    id: uuid.UUID
    device_id: str
    lat: float
    lon: float
    altitude: float | None
    captured_at: datetime
    heading: float
    pitch: float | None
    roll: float | None
    yaw: float | None
    hash: str
    binding_version: int
    media_url: str
    thumbnail_url: str


class ReconOptions(BaseModel):
    """Per-scene overrides of the worker defaults (RECON_* settings)."""

    camera_model: Literal["SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV", "OPENCV_FISHEYE"] | None = None
    focal_length_factor: float | None = Field(default=None, gt=0.05, le=5)
    max_image_size: int | None = Field(default=None, ge=256, le=6000)
    pair_window_s: float | None = Field(default=None, gt=0, le=600)


class SceneCreate(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    radius_m: float = Field(gt=0, le=10_000)
    since: datetime
    until: datetime
    reconstruct: bool = True
    recon: ReconOptions | None = None

    @field_validator("since", "until")
    @classmethod
    def _tz(cls, value: datetime) -> datetime:
        return _aware(value)

    @model_validator(mode="after")
    def _window(self):
        if self.until <= self.since:
            raise ValueError("until must be after since")
        return self


class SceneOut(BaseModel):
    id: uuid.UUID
    lat: float
    lon: float
    radius_m: float
    time_start: datetime
    time_end: datetime
    status: SceneStatus
    capture_count: int
    registered_count: int | None
    point_count: int | None
    sub_model_count: int | None
    recon_options: dict | None
    sparse_ply_url: str | None
    frustums_url: str | None
    summary_url: str | None
    error: str | None
    created_at: datetime | None
    started_at: datetime | None
    completed_at: datetime | None


class TimelineEntry(BaseModel):
    capture_id: uuid.UUID
    device_id: str
    lat: float
    lon: float
    heading: float
    pitch: float | None
    captured_at: datetime
    thumbnail_url: str


class LiveUpdate(BaseModel):
    type: str = "capture"
    capture_id: uuid.UUID
    device_id: str
    lat: float
    lon: float
    heading: float
    pitch: float | None
    captured_at: datetime
