"""Celery worker: reconstruct a scene from the captures inside its radius and time window."""

from __future__ import annotations

import json
import logging
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

from celery import Celery
from sqlalchemy import select

from vouch_recon.colmap import Colmap
from vouch_recon.pairs import ImageRecord
from vouch_recon.sfm import SfmOptions, run_sfm

from .config import get_settings
from .db import sync_session
from .models import Scene, SceneStatus, captures_in_window
from .storage import get_storage

log = logging.getLogger(__name__)
settings = get_settings()

celery_app = Celery("vouch", broker=settings.REDIS_URL, backend=settings.REDIS_URL)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_default_queue="reconstruction",
    worker_prefetch_multiplier=1,  # one CPU/GPU-heavy job per worker process at a time
    task_acks_late=True,
    broker_connection_retry_on_startup=True,
)

EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png"}


def enqueue_reconstruction(scene_id: uuid.UUID) -> str:
    return celery_app.send_task("vouch.reconstruct_scene", args=[str(scene_id)]).id


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:64] or "device"


def _now() -> datetime:
    return datetime.now(timezone.utc)


@celery_app.task(name="vouch.reconstruct_scene")
def reconstruct_scene(scene_id: str) -> dict:
    sid = uuid.UUID(scene_id)
    storage = get_storage()
    workdir = Path(settings.RECON_WORKDIR) / scene_id

    with sync_session() as session:
        scene = session.get(Scene, sid)
        if scene is None:
            return {"scene_id": scene_id, "status": "missing"}
        scene.status, scene.started_at, scene.error = SceneStatus.processing, _now(), None
        session.commit()
        center = select(Scene.center).where(Scene.id == sid).scalar_subquery()
        captures = session.scalars(
            captures_in_window(center, scene.radius_m, scene.time_start, scene.time_end)).all()
        rows = [(c.id, c.device_id, c.media_key, c.content_type, c.captured_at) for c in captures]
        overrides = dict(scene.recon_options or {})

    try:
        if workdir.exists():
            shutil.rmtree(workdir)
        images = workdir / "images"
        records = []
        for cid, device, key, content_type, captured_at in rows:
            name = f"{_safe(device)}/{captured_at.strftime('%Y%m%dT%H%M%S%f')}_{cid.hex[:8]}{EXTENSIONS.get(content_type, '.jpg')}"
            path = images / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(storage.get(key))
            records.append(ImageRecord(name=name, device=_safe(device), timestamp=captured_at.timestamp()))

        options = SfmOptions(
            camera_model=overrides.get("camera_model", settings.RECON_CAMERA_MODEL),
            focal_length_factor=overrides.get("focal_length_factor", settings.RECON_FOCAL_LENGTH_FACTOR),
            max_image_size=overrides.get("max_image_size", settings.RECON_MAX_IMAGE_SIZE),
            matcher="pairs",
            sequential_overlap=settings.RECON_SEQUENTIAL_OVERLAP,
            pair_window_s=overrides.get("pair_window_s", settings.RECON_PAIR_WINDOW_SECONDS),
        )
        result = run_sfm(images, workdir / "sfm", options, records=records, colmap=Colmap(settings.COLMAP_BIN))
        if result.best_model is None:
            raise RuntimeError("COLMAP produced no reconstruction")
        best = result.models[result.best_model]
        prefix = f"scenes/{scene_id}"
        storage.put(f"{prefix}/sparse.ply", Path(result.sparse_ply).read_bytes(), "application/octet-stream")
        storage.put(f"{prefix}/frustums.json", Path(result.frustums).read_bytes(), "application/json")
        storage.put(f"{prefix}/summary.json", json.dumps(result.to_dict(), indent=2).encode(), "application/json")

        with sync_session() as session:
            scene = session.get(Scene, sid)
            scene.status = SceneStatus.complete
            scene.capture_count = len(rows)
            scene.registered_count = best["registered_images"]
            scene.point_count = best["points"]
            scene.sub_model_count = len(result.models)
            scene.sparse_ply_key = f"{prefix}/sparse.ply"
            scene.frustums_key = f"{prefix}/frustums.json"
            scene.summary_key = f"{prefix}/summary.json"
            scene.completed_at = _now()
            session.commit()
        return {"scene_id": scene_id, "status": "complete", "registered": best["registered_images"],
                "images": len(rows), "points": best["points"], "sub_models": len(result.models)}
    except Exception as exc:  # recorded on the scene; not retried (COLMAP failures are deterministic)
        log.exception("reconstruction failed for scene %s", scene_id)
        with sync_session() as session:
            scene = session.get(Scene, sid)
            scene.status, scene.error, scene.completed_at = SceneStatus.failed, str(exc)[-2000:], _now()
            session.commit()
        return {"scene_id": scene_id, "status": "failed", "error": str(exc)[-500:]}
    finally:
        if not settings.RECON_KEEP_WORKDIR:
            shutil.rmtree(workdir, ignore_errors=True)
