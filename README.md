# Vouch

Vouch takes images from many independent capture devices and turns them into multi-view data whose origin can be checked, then into 3D. At the shutter, each capture is bound to its bytes, position, time and compass heading with a SHA-256 hash. The server recomputes that hash on upload and rejects anything that does not match. It stores accepted captures with their sensor metadata in PostGIS, and groups them into scenes by place and time window. A worker reconstructs each scene with COLMAP structure-from-motion, estimating one set of intrinsics per device and returning camera poses for every device plus a sparse point cloud. These can be handed to an external Gaussian-splatting trainer. Going from such reconstructions to environments a simulator can step for robot learning is the open part; [ROADMAP.md](ROADMAP.md) states it as research questions.

This repository is a curated rewrite of the April 2026 hackathon code ([Context](#context)); the TUM VI demo and server tests were run in November 2026.

![Two-camera demo: the reconstruction with one frustum per registered image, then each input frame next to its estimated pose](docs/img/demo_two_cameras.gif)
*Public two-camera sequence (TUM VI room4, CC BY 4.0) through this repo's pipeline: 146 of 154 images from two devices registered in one model. The animation opens on the finished model (points coloured by height, frustums by device) and orbits it. It then replays the input frames in capture order, each next to the pose estimated for it; frames that did not register are dimmed. The model itself is in [docs/demo](docs/demo/) and opens in the viewer without the dataset download (see [How to run](#how-to-run)).*

## Architecture

```mermaid
flowchart LR
    subgraph Devices["Capture devices"]
        D1["device A<br/>image + lat/lon/time/heading<br/>+ pitch/roll/yaw/altitude"]
        D2["device B"]
        D3["device N"]
    end
    B["binding at the shutter<br/>SHA-256(bytes ‖ lat:lon:UTC:heading)"]
    subgraph Server["API (FastAPI)"]
        U["POST /captures<br/>recompute hash: 400 mismatch, 409 duplicate"]
        Q["GET /captures/nearby<br/>GET /scenes/{id}/timeline<br/>WS /scenes/{id}/live"]
        S["POST /scenes<br/>centre + radius + time window"]
    end
    PG[("PostgreSQL + PostGIS<br/>captures, scenes")]
    OS[("object storage<br/>local dir or S3-compatible")]
    R[["Redis + Celery<br/>reconstruction queue"]]
    W["worker: vouch_recon<br/>COLMAP SfM, per-device intrinsics,<br/>time-window + sequential pairs"]
    O["sparse.ply · frustums.json · summary.json"]
    V["viewer (three.js)<br/>points + frustums per device"]
    T["external 3DGS trainer<br/>(not bundled, needs CUDA)"]

    D1 & D2 & D3 --> B --> U
    U --> PG & OS
    Q --- PG
    S --> PG
    S --> R --> W
    W --> PG
    OS --> W --> O --> OS
    O --> V
    O -.-> T -.-> V
```

## What is implemented

| Part | Where | State |
|---|---|---|
| Capture binding (v1): Python reference, Swift reference, shared golden vectors | `src/vouch_provenance/`, `clients/swift/`, `tests/binding_vectors.json` | Both implementations pass the same 6 vectors, including a rounding tie and sub-second truncation |
| Upload with server-side binding check, duplicate detection, thumbnails | `src/vouch_server/api/captures.py` | Tested: flipped byte → 400, changed latitude → 400, duplicate → 409 |
| Spatial/temporal queries: nearby captures (metres, PostGIS geography), scene windows, ±N s timeline | `src/vouch_server/api/` | Tested against the running stack |
| Live updates: WebSocket per scene and a global stream | `src/vouch_server/live.py` | Tested: scene subscribers receive new captures |
| Reconstruction queue: scenes → Celery/Redis → worker; per-scene camera options | `src/vouch_server/tasks.py` | Runs end-to-end on the demo data in Docker (below) |
| SfM orchestration around COLMAP: per-device intrinsics, sequential + cross-device time-window pairs (or sequential/exhaustive matchers), multi-model summary, option names adapted to the installed COLMAP | `src/vouch_recon/` | Tested with COLMAP 4.0.3 (local) and 3.10 (worker image) |
| Pose export (`frustums.json`), point export, still and animation renderer | `src/vouch_recon/export.py`, `render.py`, `scripts/make_demo_gif.py` | |
| Hand-off to an external 3D Gaussian Splatting trainer (undistorted COLMAP scene + configurable command) | `src/vouch_recon/splat.py` | Command building is unit-tested; training itself is not run here (needs CUDA) |
| Viewer: sparse cloud + per-device frustums + sub-model filter; Gaussian-splat mode | `viewer/index.html` | |
| Evaluation against motion-capture ground truth | `scripts/eval_tumvi.py` | Numbers below |

Not implemented, and not claimed: device signatures; authentication (`device_id` is whatever the client sends); video upload (the original app bound and uploaded video plus a 5 Hz pose track; this API accepts images); dense multi-view stereo; 3DGS training inside this repo; automatic clock-offset estimation between devices. Open research directions are in [ROADMAP.md](ROADMAP.md).

## Results

All numbers come from actual runs; none are estimates.

**Public demo: two cameras, motion-capture ground truth.** TUM VI room4 has two fisheye cameras (about 195°) on one handheld rig, with motion-capture poses for the whole sequence. `scripts/prepare_demo_frames.py` keeps 1 frame per second, dropping frames where the rig points more than 10° below the horizon, because the operator's shoes enter the fisheye's view there. That leaves 154 images, which were checked visually for people. The pipeline is not told that the two cameras are rigidly mounted or what their calibration is: it uses the OPENCV_FISHEYE model, a generic focal prior of 0.37 × image width, and one camera per device.

COLMAP's multi-threaded steps make repeated runs differ slightly, so each value below is the range over identical runs: three local runs, including one from a fresh clone, and two worker runs.

| | Local (`make demo`, COLMAP 4.0.3, laptop CPU) | Worker in Docker (`scripts/stack_demo.py`, COLMAP 3.10, CPU) |
|---|---|---|
| Registered images | 146 / 154 (73 + 73), 1 model, every run | 146 / 154 (73 + 73), 1 model, every run |
| Sparse points | 5,203–5,238 | 5,253–5,668 |
| Mean reprojection error | 0.47 px | 0.57–0.80 px |
| Time | under 30 s for the full script, excluding the download | 30–55 s from queued to complete |

Against the ground truth (local runs, `outputs/demo/eval.json`; [docs/demo/eval.json](docs/demo/eval.json) is from one of them). SfM has no metric scale and an arbitrary world frame, so `scripts/eval_tumvi.py` first aligns each reconstruction to the motion capture with a Sim(3) transform (scale, rotation, translation). The transform is fitted by least squares, using Umeyama's closed-form solution, between the estimated and ground-truth camera centres of all 146 registered images, both devices together. The ground-truth centres are the motion-capture rig poses combined with the published camera–IMU calibration.
- **Camera centres vs motion capture:** RMSE 1.63–1.74 cm, median 1.08–1.12 cm, after the Sim(3) alignment.
- **Focal length vs the published calibration:** within 0.30–0.34 % (cam0) and 0.22–0.23 % (cam1), compared directly with no alignment. The principal point is kept at the image centre (COLMAP's default) and is not estimated.
- **Two devices in one frame:** at the 73 timestamps where both cameras registered, the recovered camera-to-camera offset has a median of 10.86–10.88 cm, against the calibrated 10.11 cm (median absolute error 0.75–0.77 cm). The offset is converted from SfM units to metres with the scale of the same Sim(3) fit. That scale comes from the whole trajectory, not from the rig, so the figure checks that the two devices are placed consistently within one reconstruction; it is not an independent metric measurement of the rig. The median relative-rotation error is 0.74–0.75°; it does not depend on the alignment.

**Earlier captures (April 2026, the prototype's version of this pipeline).** Each was one phone walking around a scene: frames extracted at 3 fps, then COLMAP sparse SfM, then the reference 3D Gaussian Splatting implementation (30k iterations) on a rented GPU. The captures themselves are not published.

| Capture | Frames | Sub-models | Largest sub-model | Sparse points | Gaussians |
|---|---|---|---|---|---|
| Stanford fountain | 229 | 4 | 194 cameras | 77,452 | 3.44 M |
| AGI House | 638 | 7 | 184 cameras | 54,158 | 3.83 M |

![Stanford fountain: sparse reconstruction with the 194 camera frustums of the walk-around](docs/img/stanford_sparse_frustums.jpg)
*Stanford fountain: 77,452 sparse points and the 194 registered camera poses (largest sub-model).*

![Stanford fountain: frame rendered from the trained Gaussian splat](docs/img/stanford_splat_frame.jpg)
*Stanford fountain: a frame rendered from the 3.44 M-Gaussian splat in the viewer.*

## Known limitations

- **Uncoordinated multi-phone footage fragmented.** On wide-baseline footage from several uncoordinated phones filming the same scene from different positions, cross-device registration fragmented into per-device sub-models. No single model spanned all devices. Even the single-phone walk-arounds above split into 4 and 7 sub-models; the numbers are for the largest.
- **The demo is the easy multi-device case.** The two demo cameras are hardware-synchronised, 10 cm apart and point the same way. Cross-device pairs come from capture times, which only works when clocks agree. Uncoordinated devices with unknown clock offsets are the first open question in [ROADMAP.md](ROADMAP.md).
- **Binding scope (v1, as built).** The hash covers the media bytes (the whole file), latitude and longitude (6 decimals), capture time to the second, and heading (2 decimals). Altitude, pitch, roll, yaw and pose samples are stored but not bound. There is no device signature, so a matching hash shows that bytes and fields are unchanged since hashing, not who hashed them or whether the values were true. Details: [docs/capture-binding.md](docs/capture-binding.md).
- **Synthetic demo metadata.** The demo dataset has no GPS. Positions, heading, pitch and roll are derived from its motion capture, and lat/lon are local metres placed on a placeholder origin (0, 0).
- **Worker job: tested end-to-end.** `scripts/stack_demo.py` against `docker compose up` uploads the 154 demo images with client-side hashes, runs the negative checks, creates a scene, watches its live channel, queues reconstruction, and waits for the worker's COLMAP run to finish (results above). It is a single CPU worker with no GPU, no retries and no job cancellation. Live updates are fanned out per API process.
- **Gaussian splatting is external.** It is not bundled and not exercised by this repo's tests; it needs CUDA and a trainer whose licence fits your use.

## How to run

**Quick look (no download).** [docs/demo](docs/demo/) holds the output of one demo run: the sparse point cloud, the camera poses of both devices, and the ground-truth metrics (`eval.json`). From a clone, the viewer opens it without the dataset, COLMAP or any install; the page only loads three.js from a CDN:

```bash
python3 -m http.server 8080
# open http://localhost:8080/viewer/?ply=/docs/demo/sparse.ply&frustums=/docs/demo/frustums.json
```

Everything else needs Python 3.11+, COLMAP on `PATH` (e.g. `brew install colmap` or `apt install colmap`), and curl. Docker is needed only for the server stack.

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"   # or: make install PYTHON=python3.12
.venv/bin/python -m pytest                                        # unit tests; the COLMAP test runs once demo data exists
```

**Local demo (no Docker).** This downloads TUM VI room4 (about 1.36 GB, MD5-checked), prepares the 154-image set, runs SfM, compares against ground truth and renders a still:

```bash
PYTHON=.venv/bin/python bash scripts/run_demo.sh                  # or: make demo
.venv/bin/python scripts/make_demo_gif.py                         # optional: the animation above for your run (needs ffmpeg)
.venv/bin/python -m http.server 8080
# open http://localhost:8080/viewer/?ply=/outputs/demo/sparse.ply&frustums=/outputs/demo/frustums.json
```

**Server stack (API, worker, PostGIS, Redis).** Run this after the local demo has prepared `data/demo`:

```bash
cp .env.example .env            # then set POSTGRES_PASSWORD
docker compose up -d --build
.venv/bin/python scripts/stack_demo.py
# open http://localhost:8080/viewer/?api=http://localhost:8000&scene=<scene id printed by stack_demo>
```

API docs are served at `http://localhost:8000/docs`, with a copy in [docs/openapi.json](docs/openapi.json). The PostGIS image is amd64-only and runs emulated on arm64 hosts.

**Your own captures.** Put images in one folder per device (`images/<device>/...`). Optionally add a manifest of capture times (`[{"image": "<device>/x.jpg", "device": "<device>", "timestamp": 1714050000.25}]`) to enable time-window pairs:

```bash
.venv/bin/vouch-recon sfm --images images --out workspace [--manifest captures.json] [--camera-model OPENCV]
.venv/bin/vouch-recon render --ply workspace/sparse.ply --frustums workspace/frustums.json --out still.png
.venv/bin/vouch-recon frames video.mp4 --device phone1 --out images --fps 3   # from video
```

**Optional splatting with an external trainer.** This needs a CUDA machine and a trainer you install yourself, e.g. nerfstudio's splatfacto or gsplat:

```bash
.venv/bin/vouch-recon prepare-splat --images images --model workspace/sparse/0 --scene-dir scene
VOUCH_SPLAT_COMMAND='ns-train splatfacto --data {scene_dir} --output-dir {output_dir} colmap --colmap-path sparse/0' \
  .venv/bin/vouch-recon train-splat --scene-dir scene --output-dir splat_out
```

## Repository layout

```
src/vouch_provenance/   capture binding (v1): canonical string, hash, verify
src/vouch_recon/        COLMAP orchestration, pairing, model I/O, export, alignment, renderer, splat hand-off, CLI
src/vouch_server/       FastAPI app, PostGIS models + migration, storage, live channel, Celery worker
clients/swift/          Swift reference of the binding + vector check
viewer/                 static three.js viewer
scripts/                demo data fetch/prepare, local demo, ground-truth evaluation, demo animation, stack end-to-end check
tests/                  unit tests, golden vectors, COLMAP integration test
docs/                   capture-binding spec, architecture notes, OpenAPI schema, images
docs/demo/              output of one demo run (sparse cloud, camera poses, metrics) for the viewer
```

## Context

The first version was built at **AGI House, Hack the Impossible** (Hillsborough, CA, SF Bay Area) in April 2026, where it placed **2nd**. Judges: Sebastian Thrun, Radu Rusu, Hendrik Dahlkamp. This repository is a curated rewrite of the parts that concern capture binding, spatial and temporal grouping, and reconstruction. The public demo, the ground-truth evaluation and the containerised worker test were added for it.

A follow-up iteration, built by collaborators at a later hackathon, replaced the SfM front end with feed-forward reconstruction. Structure-from-motion recovers poses by matching features between images and refining poses and points with bundle adjustment. In the follow-up, VGGT predicted camera poses and depth for all frames in a single forward pass, and AnySplat predicted 3D Gaussians directly from unposed photos. That approach gives results in seconds to minutes with no per-scene optimisation, at the cost of a GPU requirement and model licence constraints. That code is not included here.

## Credits

Mohamad Hagog: reconstruction pipeline (COLMAP SfM orchestration, 3D Gaussian Splatting, camera-pose export), the 3D viewer, and the backend's core: data model, capture-binding check, spatial and temporal queries, scene/reconstruction API, job queue. Capture app, map dashboard, parts of the backend and a follow-up iteration were built with collaborators.

## Data and third-party software

- **Demo data.** TUM VI benchmark ([dataset page](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset); Schubert et al., "The TUM VI Benchmark for Evaluating Visual-Inertial Odometry", IROS 2018), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset is downloaded at run time and not redistributed. Derived from it and included here: `docs/img/demo_two_cameras.gif` (selected room4 frames, downscaled and brightened, next to renders of the reconstruction) and `docs/demo/` (a reconstruction this repo's pipeline computed from selected frames).
- **Dependencies.** COLMAP (BSD-3-Clause) is called as a binary. three.js and GaussianSplats3D (both MIT) are loaded by the viewer from a CDN at pinned versions. Python dependencies are listed in `pyproject.toml`.
- **Splat trainer.** The reference 3D Gaussian Splatting implementation used for the earlier captures has a non-commercial licence and is not included. Check the licence of any trainer you plug in.
