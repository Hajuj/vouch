# Architecture notes

## Components

| Component | Responsibility | Depends on |
|---|---|---|
| `vouch_provenance` | Canonical string and hash for capture binding | standard library only |
| `vouch_recon` | Frames, pair selection, COLMAP orchestration, model parsing, export, alignment, rendering, splat hand-off | NumPy, Pillow, COLMAP binary |
| `vouch_server` API | Upload + binding check, spatial and temporal queries, scenes, live channel | FastAPI, SQLAlchemy/GeoAlchemy2, psycopg |
| `vouch_server` worker | Reconstruction jobs | Celery, Redis, `vouch_recon` |
| PostgreSQL + PostGIS | Captures and scenes; geography casts for distances in metres | |
| Object storage | Media, thumbnails, reconstruction outputs | local directory or any S3-compatible store |
| `viewer/` | Static three.js page: point cloud, per-device frustums, splats | CDN at pinned versions |

## Data model

**`captures`**
- `id`, `device_id`
- `media_key`, `thumbnail_key`, `content_type`, `size_bytes`
- `location` (POINT, SRID 4326), `altitude`, `captured_at`
- `heading`, `pitch`, `roll`, `yaw`
- `hash` (unique), `binding_version`

Indexes: `captured_at`, `device_id`, and GiST on `location::geography`.

**`scenes`**
- `id`, `center` (POINT), `radius_m`, `time_start`, `time_end`
- `status` (`created`, `queued`, `processing`, `complete`, `failed`)
- `capture_count`, `registered_count`, `point_count`, `sub_model_count`
- `recon_options` (JSON)
- output keys, `error`, timestamps

A scene is a query, not a stored list of captures: its captures are those within `radius_m` metres of `center` and inside `[time_start, time_end]`. Captures that arrive later join the scene automatically and are pushed to its live channel.

## Reconstruction job

1. The worker marks the scene `processing` and selects its captures.
2. It downloads them to `images/<device_id>/<time>_<id>.jpg`. One folder per device means one set of intrinsics per device.
3. It builds candidate pairs:
   - sequential pairs within each device (overlap 10 by default);
   - cross-device pairs whose capture times lie within a window (1 s by default). This assumes the devices' clocks agree.
4. COLMAP runs: feature extraction (CPU), `matches_importer` on those pairs, then the incremental mapper. The mapper can return several sub-models.
5. The worker writes outputs to storage:
   - `scenes/<id>/sparse.ply` (largest sub-model);
   - `frustums.json` (camera poses of all sub-models, tagged by device);
   - `summary.json` (per-sub-model counts, per-device registration, reprojection error, timings, COLMAP version).
6. It marks the scene `complete`, or `failed` with the error text.

Per-scene options (`camera_model`, `focal_length_factor`, `max_image_size`, `pair_window_s`) override the worker defaults. The COLMAP wrapper reads the installed binary's `-h` output and uses the option names that version accepts. It is tested with 3.10 and 4.0.3.

## Storage keys

```
captures/YYYY/MM/DD/<capture id>.<jpg|png>
thumbnails/YYYY/MM/DD/<capture id>.jpg
scenes/<scene id>/{sparse.ply, frustums.json, summary.json}
```

With local storage, the API serves these files at `/files/<key>`. With S3-compatible storage, clients get presigned URLs.

## Deliberately absent

- Authentication and device keys.
- Video ingestion.
- Dense multi-view stereo.
- In-repo splat training.
- Cross-process live fan-out.
- Job cancellation.
- Deployment configuration for any hosting provider.
