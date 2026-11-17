from __future__ import annotations

from geoalchemy2 import Geography
from geoalchemy2.functions import ST_X, ST_Y
from sqlalchemy import cast, func

from ..models import Capture, Scene
from ..schemas import CaptureOut, SceneOut
from ..storage import Storage

GEOGRAPHY = Geography(srid=4326)


def point(lon: float, lat: float):
    return func.ST_SetSRID(func.ST_MakePoint(lon, lat), 4326)


def within(geom, center, radius_m):
    return func.ST_DWithin(cast(geom, GEOGRAPHY), cast(center, GEOGRAPHY), radius_m)


def capture_columns():
    return (Capture, ST_X(Capture.location).label("lon"), ST_Y(Capture.location).label("lat"))


def scene_columns():
    return (Scene, ST_X(Scene.center).label("lon"), ST_Y(Scene.center).label("lat"))


def capture_out(c: Capture, lon: float, lat: float, storage: Storage) -> CaptureOut:
    return CaptureOut(
        id=c.id, device_id=c.device_id, lat=lat, lon=lon, altitude=c.altitude,
        captured_at=c.captured_at, heading=c.heading, pitch=c.pitch, roll=c.roll, yaw=c.yaw,
        hash=c.hash, binding_version=c.binding_version,
        media_url=storage.url(c.media_key), thumbnail_url=storage.url(c.thumbnail_key),
    )


def scene_out(s: Scene, lon: float, lat: float, storage: Storage) -> SceneOut:
    def url(key):
        return storage.url(key) if key else None

    return SceneOut(
        id=s.id, lat=lat, lon=lon, radius_m=s.radius_m, time_start=s.time_start, time_end=s.time_end,
        status=s.status, capture_count=s.capture_count, registered_count=s.registered_count,
        point_count=s.point_count, sub_model_count=s.sub_model_count, recon_options=s.recon_options,
        sparse_ply_url=url(s.sparse_ply_key), frustums_url=url(s.frustums_key), summary_url=url(s.summary_key),
        error=s.error, created_at=s.created_at, started_at=s.started_at, completed_at=s.completed_at,
    )
