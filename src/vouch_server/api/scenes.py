from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime, timedelta

from fastapi import APIRouter, Body, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from geoalchemy2.shape import from_shape
from shapely.geometry import Point
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .. import live
from ..db import get_session
from ..models import Capture, Scene, SceneStatus, captures_in_window
from ..schemas import CaptureOut, ReconOptions, SceneCreate, SceneOut, TimelineEntry
from ..storage import Storage, get_storage
from .common import capture_columns, capture_out, point, scene_columns, scene_out, within

router = APIRouter(prefix="/scenes", tags=["scenes"])
MIN_CAPTURES = 3


def _center(scene_id: uuid.UUID):
    """The stored centre as a SQL expression (a loaded WKB value cannot be cast to geography)."""
    return select(Scene.center).where(Scene.id == scene_id).scalar_subquery()


def get_enqueuer() -> Callable[[uuid.UUID], str]:
    from ..tasks import enqueue_reconstruction

    return enqueue_reconstruction


async def _count(session: AsyncSession, center, radius_m, start, end) -> int:
    sub = captures_in_window(center, radius_m, start, end).subquery()
    return int(await session.scalar(select(func.count()).select_from(sub)))


async def _load(session: AsyncSession, scene_id: uuid.UUID):
    stmt = select(*scene_columns()).where(Scene.id == scene_id).execution_options(populate_existing=True)
    row = (await session.execute(stmt)).one_or_none()
    if row is None:
        raise HTTPException(404, "scene not found")
    return row


def _enqueue(enqueue, scene_id):
    try:
        enqueue(scene_id)
    except Exception as exc:  # broker unreachable
        raise HTTPException(503, f"could not queue reconstruction: {exc}")


@router.post("", response_model=SceneOut, status_code=201,
             summary="Define a scene (centre, radius, time window); optionally queue reconstruction")
async def create_scene(body: SceneCreate, session: AsyncSession = Depends(get_session),
                       storage: Storage = Depends(get_storage), enqueue=Depends(get_enqueuer)):
    count = await _count(session, point(body.lon, body.lat), body.radius_m, body.since, body.until)
    if body.reconstruct and count < MIN_CAPTURES:
        raise HTTPException(422, f"{count} captures in this window; reconstruction needs at least {MIN_CAPTURES}")
    scene = Scene(
        center=from_shape(Point(body.lon, body.lat), srid=4326), radius_m=body.radius_m,
        time_start=body.since, time_end=body.until, capture_count=count,
        status=SceneStatus.queued if body.reconstruct else SceneStatus.created,
        recon_options=body.recon.model_dump(exclude_none=True) if body.recon else None,
    )
    session.add(scene)
    await session.commit()
    if body.reconstruct:
        _enqueue(enqueue, scene.id)
    row = await _load(session, scene.id)
    return scene_out(row.Scene, row.lon, row.lat, storage)


@router.post("/{scene_id}/reconstruct", response_model=SceneOut, status_code=202)
async def reconstruct(scene_id: uuid.UUID, options: ReconOptions | None = Body(default=None),
                      session: AsyncSession = Depends(get_session),
                      storage: Storage = Depends(get_storage), enqueue=Depends(get_enqueuer)):
    """Queue (or re-run) reconstruction; an optional body overrides the worker's camera settings."""
    row = await _load(session, scene_id)
    scene = row.Scene
    if scene.status in (SceneStatus.queued, SceneStatus.processing):
        raise HTTPException(409, f"scene is already {scene.status.value}")
    count = await _count(session, _center(scene_id), scene.radius_m, scene.time_start, scene.time_end)
    if count < MIN_CAPTURES:
        raise HTTPException(422, f"{count} captures in this window; reconstruction needs at least {MIN_CAPTURES}")
    scene.capture_count, scene.status, scene.error = count, SceneStatus.queued, None
    if options is not None:
        scene.recon_options = options.model_dump(exclude_none=True)
    await session.commit()
    _enqueue(enqueue, scene.id)
    row = await _load(session, scene_id)
    return scene_out(row.Scene, row.lon, row.lat, storage)


@router.get("/{scene_id}", response_model=SceneOut)
async def get_scene(scene_id: uuid.UUID, session: AsyncSession = Depends(get_session),
                    storage: Storage = Depends(get_storage)):
    row = await _load(session, scene_id)
    return scene_out(row.Scene, row.lon, row.lat, storage)


@router.get("/{scene_id}/captures", response_model=list[CaptureOut])
async def scene_captures(scene_id: uuid.UUID, session: AsyncSession = Depends(get_session),
                         storage: Storage = Depends(get_storage)):
    scene = (await _load(session, scene_id)).Scene
    stmt = select(*capture_columns()).where(
        within(Capture.location, _center(scene_id), scene.radius_m),
        Capture.captured_at.between(scene.time_start, scene.time_end),
    ).order_by(Capture.captured_at, Capture.device_id)
    return [capture_out(r.Capture, r.lon, r.lat, storage) for r in (await session.execute(stmt)).all()]


@router.get("/{scene_id}/timeline", response_model=list[TimelineEntry],
            summary="Where each device was and which way it faced around one instant")
async def timeline(scene_id: uuid.UUID, at: datetime, window_s: float = Query(5.0, gt=0, le=600),
                   session: AsyncSession = Depends(get_session), storage: Storage = Depends(get_storage)):
    scene = (await _load(session, scene_id)).Scene
    stmt = select(*capture_columns()).where(
        within(Capture.location, _center(scene_id), scene.radius_m),
        Capture.captured_at.between(at - timedelta(seconds=window_s), at + timedelta(seconds=window_s)),
    ).order_by(Capture.captured_at, Capture.device_id)
    return [
        TimelineEntry(capture_id=r.Capture.id, device_id=r.Capture.device_id, lat=r.lat, lon=r.lon,
                      heading=r.Capture.heading, pitch=r.Capture.pitch, captured_at=r.Capture.captured_at,
                      thumbnail_url=storage.url(r.Capture.thumbnail_key))
        for r in (await session.execute(stmt)).all()
    ]


@router.websocket("/{scene_id}/live")
async def scene_live(ws: WebSocket, scene_id: uuid.UUID):
    """New captures that fall inside this scene's radius and time window."""
    await ws.accept()
    channel = str(scene_id)
    live.subscribe(channel, ws)
    try:
        await ws.send_json({"type": "connected", "scene_id": channel})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        live.unsubscribe(channel, ws)
