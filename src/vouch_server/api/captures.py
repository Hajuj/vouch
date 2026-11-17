from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from geoalchemy2.shape import from_shape
from pydantic import ValidationError
from shapely.geometry import Point
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from vouch_provenance import BINDING_VERSION, verify_binding

from .. import live
from ..config import get_settings
from ..db import get_session
from ..models import Capture, Scene
from ..schemas import CaptureMetadata, CaptureOut, LiveUpdate
from ..storage import Storage, get_storage
from ..thumbnail import make_thumbnail
from .common import capture_columns, capture_out, point, within

router = APIRouter(prefix="/captures", tags=["captures"])
EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png"}


@router.post("", response_model=CaptureOut, status_code=201, summary="Upload one image with its bound metadata")
async def upload_capture(
    file: UploadFile = File(..., description="JPEG or PNG; the exact bytes the binding hash was computed over"),
    metadata: str = Form(..., description="JSON: lat, lon, captured_at, heading, hash; optional altitude, pitch, roll, yaw"),
    device_id: str = Form(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$",
                          description="Stable per-device identifier; images are grouped by it for intrinsics"),
    session: AsyncSession = Depends(get_session),
    storage: Storage = Depends(get_storage),
):
    settings = get_settings()
    try:
        meta = CaptureMetadata.model_validate_json(metadata)
    except ValidationError as exc:
        raise HTTPException(422, json.loads(exc.json(include_url=False)))
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in EXTENSIONS:
        raise HTTPException(415, "only image/jpeg and image/png are accepted")
    data = await file.read(settings.MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large")
    if not verify_binding(data, meta.lat, meta.lon, meta.captured_at, meta.heading, meta.hash):
        raise HTTPException(400, "binding hash does not match the uploaded bytes and metadata")
    digest = meta.hash.lower()
    if await session.scalar(select(Capture.id).where(Capture.hash == digest)):
        raise HTTPException(409, "a capture with this hash already exists")
    try:
        thumb = await run_in_threadpool(make_thumbnail, data)
    except Exception:
        raise HTTPException(400, "file is not a readable image")

    capture_id = uuid.uuid4()
    day = meta.captured_at.astimezone(timezone.utc)
    media_key = f"captures/{day:%Y/%m/%d}/{capture_id}{EXTENSIONS[content_type]}"
    thumb_key = f"thumbnails/{day:%Y/%m/%d}/{capture_id}.jpg"
    await run_in_threadpool(storage.put, media_key, data, content_type)
    await run_in_threadpool(storage.put, thumb_key, thumb, "image/jpeg")

    capture = Capture(
        id=capture_id, device_id=device_id, media_key=media_key, thumbnail_key=thumb_key,
        content_type=content_type, size_bytes=len(data),
        location=from_shape(Point(meta.lon, meta.lat), srid=4326), altitude=meta.altitude,
        captured_at=meta.captured_at, heading=meta.heading, pitch=meta.pitch, roll=meta.roll, yaw=meta.yaw,
        hash=digest, binding_version=BINDING_VERSION,
    )
    session.add(capture)
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(409, "a capture with this hash already exists")

    # Live fan-out: everyone on the global stream plus subscribers of scenes that contain this capture.
    scene_ids = (await session.scalars(
        select(Scene.id).where(
            within(point(meta.lon, meta.lat), Scene.center, Scene.radius_m),
            Scene.time_start <= meta.captured_at, Scene.time_end >= meta.captured_at,
        )
    )).all()
    update = LiveUpdate(capture_id=capture_id, device_id=device_id, lat=meta.lat, lon=meta.lon,
                        heading=meta.heading, pitch=meta.pitch, captured_at=meta.captured_at)
    await live.publish([live.GLOBAL] + [str(s) for s in scene_ids], update.model_dump(mode="json"))
    return capture_out(capture, meta.lon, meta.lat, storage)


@router.get("/nearby", response_model=list[CaptureOut], summary="Captures within a radius, optionally in a time window")
async def nearby(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius_m: float = Query(100.0, gt=0, le=50_000),
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = Query(200, ge=1, le=2000),
    session: AsyncSession = Depends(get_session),
    storage: Storage = Depends(get_storage),
):
    stmt = select(*capture_columns()).where(within(Capture.location, point(lon, lat), radius_m))
    if since:
        stmt = stmt.where(Capture.captured_at >= since)
    if until:
        stmt = stmt.where(Capture.captured_at <= until)
    rows = (await session.execute(stmt.order_by(Capture.captured_at.desc()).limit(limit))).all()
    return [capture_out(r.Capture, r.lon, r.lat, storage) for r in rows]


@router.websocket("/live")
async def live_all(ws: WebSocket):
    """Every new capture as JSON (``LiveUpdate``)."""
    await ws.accept()
    live.subscribe(live.GLOBAL, ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        live.unsubscribe(live.GLOBAL, ws)


@router.get("/{capture_id}", response_model=CaptureOut)
async def get_capture(capture_id: uuid.UUID, session: AsyncSession = Depends(get_session),
                      storage: Storage = Depends(get_storage)):
    row = (await session.execute(select(*capture_columns()).where(Capture.id == capture_id))).one_or_none()
    if row is None:
        raise HTTPException(404, "capture not found")
    return capture_out(row.Capture, row.lon, row.lat, storage)
