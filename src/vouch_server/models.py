from __future__ import annotations

import enum
import uuid
from datetime import datetime

from geoalchemy2 import Geography, Geometry
from sqlalchemy import DateTime, Enum, Float, Integer, String, Text, cast, func, select
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Capture(Base):
    """One uploaded image whose bytes matched its binding hash."""

    __tablename__ = "captures"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    device_id: Mapped[str] = mapped_column(String(64), index=True)
    media_key: Mapped[str] = mapped_column(Text)
    thumbnail_key: Mapped[str] = mapped_column(Text)
    content_type: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    location: Mapped[str] = mapped_column(Geometry("POINT", srid=4326, spatial_index=False))
    altitude: Mapped[float | None] = mapped_column(Float)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    heading: Mapped[float] = mapped_column(Float)
    pitch: Mapped[float | None] = mapped_column(Float)
    roll: Mapped[float | None] = mapped_column(Float)
    yaw: Mapped[float | None] = mapped_column(Float)
    hash: Mapped[str] = mapped_column(String(64), unique=True)
    binding_version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SceneStatus(str, enum.Enum):
    created = "created"  # no reconstruction requested (timeline / live use)
    queued = "queued"
    processing = "processing"
    complete = "complete"
    failed = "failed"


class Scene(Base):
    """A place and a time window; its captures are reconstructed together."""

    __tablename__ = "scenes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    center: Mapped[str] = mapped_column(Geometry("POINT", srid=4326, spatial_index=False))
    radius_m: Mapped[float] = mapped_column(Float)
    time_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    time_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    status: Mapped[SceneStatus] = mapped_column(Enum(SceneStatus, name="scene_status"), default=SceneStatus.created)
    capture_count: Mapped[int] = mapped_column(Integer, default=0)
    registered_count: Mapped[int | None] = mapped_column(Integer)
    point_count: Mapped[int | None] = mapped_column(Integer)
    sub_model_count: Mapped[int | None] = mapped_column(Integer)
    recon_options: Mapped[dict | None] = mapped_column(JSONB)
    sparse_ply_key: Mapped[str | None] = mapped_column(Text)
    frustums_key: Mapped[str | None] = mapped_column(Text)
    summary_key: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


def captures_in_window(center, radius_m, time_start, time_end):
    """SELECT of captures within ``radius_m`` metres of ``center`` and inside the time window."""
    geog = Geography(srid=4326)
    return (
        select(Capture)
        .where(
            func.ST_DWithin(cast(Capture.location, geog), cast(center, geog), radius_m),
            Capture.captured_at >= time_start,
            Capture.captured_at <= time_end,
        )
        .order_by(Capture.captured_at, Capture.device_id)
    )
