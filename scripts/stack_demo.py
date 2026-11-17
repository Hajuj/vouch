"""End-to-end check of the running stack (docker compose up) with the demo capture set.

1. Upload every demo image with its binding hash computed client-side (as a capture
   device would). Re-runs are idempotent: 409 duplicates are skipped.
2. Negative checks: one flipped byte, one changed coordinate, one duplicate.
3. Create a scene (no reconstruction yet), watch its live WebSocket while a few
   captures arrive, query nearby captures and the timeline.
4. Queue reconstruction, poll until the worker finishes, download the outputs.

Needs only the standard library plus this repo's ``src/`` (and ``websockets`` for
step 3's live check, which is skipped if missing).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vouch_provenance import binding_hash  # noqa: E402


def request(method, url, data=None, headers=None, timeout=60):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            return resp.status, (json.loads(body) if body and resp.headers.get_content_type() == "application/json" else body)
    except urllib.error.HTTPError as err:
        body = err.read()
        try:
            return err.code, json.loads(body)
        except ValueError:
            return err.code, body


def post_json(url, payload):
    return request("POST", url, json.dumps(payload).encode(), {"Content-Type": "application/json"})


def upload(api, image: Path, meta: dict, device: str, override_bytes: bytes | None = None):
    boundary = uuid.uuid4().hex
    content = override_bytes if override_bytes is not None else image.read_bytes()
    parts = [
        (f'--{boundary}\r\nContent-Disposition: form-data; name="metadata"\r\n\r\n{json.dumps(meta)}\r\n').encode(),
        (f'--{boundary}\r\nContent-Disposition: form-data; name="device_id"\r\n\r\n{device}\r\n').encode(),
        (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{image.name}"\r\n'
         f"Content-Type: image/jpeg\r\n\r\n").encode() + content + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    return request("POST", f"{api}/captures", b"".join(parts),
                   {"Content-Type": f"multipart/form-data; boundary={boundary}"})


def metadata_for(entry: dict, media: bytes) -> dict:
    when = datetime.fromisoformat(entry["captured_at"].replace("Z", "+00:00"))
    meta = {k: entry[k] for k in ("lat", "lon", "altitude", "heading", "pitch", "roll", "yaw")}
    meta["captured_at"] = entry["captured_at"]
    meta["hash"] = binding_hash(media, entry["lat"], entry["lon"], when, entry["heading"])
    return meta


async def watch(ws_url: str, expect: int, timeout: float) -> int:
    import websockets

    got = 0
    async with websockets.connect(ws_url) as ws:
        await ws.recv()  # {"type": "connected"}
        deadline = time.monotonic() + timeout
        while got < expect and time.monotonic() < deadline:
            try:
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - time.monotonic())))
            except asyncio.TimeoutError:
                break
            got += msg.get("type") == "capture"
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--demo", default="data/demo")
    ap.add_argument("--out", default="outputs/stack")
    ap.add_argument("--timeout", type=float, default=1800)
    args = ap.parse_args()
    api, demo, out = args.api.rstrip("/"), Path(args.demo), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    captures = json.loads((demo / "captures.json").read_text())["captures"]
    checks: dict[str, bool] = {}

    for _ in range(60):
        status, _ = request("GET", f"{api}/health")
        if status == 200:
            break
        time.sleep(2)
    else:
        print("API not reachable", file=sys.stderr)
        return 1

    # Scene first (no reconstruction yet) so the live channel can be watched during upload.
    stamps = sorted(datetime.fromisoformat(c["captured_at"].replace("Z", "+00:00")) for c in captures)
    lat = sum(c["lat"] for c in captures) / len(captures)
    lon = sum(c["lon"] for c in captures) / len(captures)
    window = {"since": stamps[0].isoformat(), "until": stamps[-1].isoformat()}
    status, scene = post_json(f"{api}/scenes", {"lat": lat, "lon": lon, "radius_m": 50, "reconstruct": False, **window})
    assert status == 201, (status, scene)
    scene_id = scene["id"]
    print(f"scene {scene_id} created ({scene['capture_count']} captures in window before upload)")

    live_target = min(10, len(captures))
    watcher = None
    try:
        import websockets  # noqa: F401

        ws_url = api.replace("http", "ws", 1) + f"/scenes/{scene_id}/live"
        loop = asyncio.new_event_loop()
        import threading

        result = {}
        watcher = threading.Thread(target=lambda: result.update(n=loop.run_until_complete(watch(ws_url, live_target, 120))))
        watcher.start()
        time.sleep(1.0)
    except ImportError:
        print("websockets not installed: skipping the live-channel check")

    uploaded = skipped = 0
    started = time.monotonic()
    for entry in captures:
        image = demo / "images" / entry["image"]
        meta = metadata_for(entry, image.read_bytes())
        status, body = upload(api, image, meta, entry["device"])
        if status == 201:
            uploaded += 1
        elif status == 409:
            skipped += 1
        else:
            print(f"upload failed for {entry['image']}: {status} {body}", file=sys.stderr)
            return 1
    print(f"uploaded {uploaded}, already present {skipped} ({time.monotonic() - started:.1f}s)")
    if watcher:
        watcher.join(timeout=130)
        checks["live: scene subscribers received new captures"] = (
            result.get("n", 0) >= live_target if uploaded >= live_target else True)
        print(f"live channel delivered {result.get('n', 0)} capture events")

    first = captures[0]
    image = demo / "images" / first["image"]
    media = image.read_bytes()
    meta = metadata_for(first, media)
    tampered = bytearray(media)
    tampered[len(tampered) // 2] ^= 0x01
    checks["one flipped byte -> 400"] = upload(api, image, meta, first["device"], bytes(tampered))[0] == 400
    moved = dict(meta, lat=meta["lat"] + 0.00001)
    checks["changed latitude -> 400"] = upload(api, image, moved, first["device"])[0] == 400
    checks["duplicate -> 409"] = upload(api, image, meta, first["device"])[0] == 409

    q = urllib.parse.urlencode({"lat": lat, "lon": lon, "radius_m": 50, "limit": 2000, **window})
    status, nearby = request("GET", f"{api}/captures/nearby?{q}")
    checks["nearby returns all demo captures"] = status == 200 and len(nearby) == len(captures)
    mid = stamps[len(stamps) // 2].isoformat()
    status, tl = request("GET", f"{api}/scenes/{scene_id}/timeline?" + urllib.parse.urlencode({"at": mid, "window_s": 1}))
    checks["timeline shows both devices at one instant"] = status == 200 and {e["device_id"] for e in tl} == {"cam0", "cam1"}

    recon = {"camera_model": "OPENCV_FISHEYE", "focal_length_factor": 0.37, "max_image_size": 512}
    status, scene = post_json(f"{api}/scenes/{scene_id}/reconstruct", recon)
    assert status == 202, (status, scene)
    print(f"reconstruction queued for {scene['capture_count']} captures; waiting for the worker...")
    started = time.monotonic()
    while time.monotonic() - started < args.timeout:
        status, scene = request("GET", f"{api}/scenes/{scene_id}")
        if scene["status"] in ("complete", "failed"):
            break
        time.sleep(5)
    elapsed = time.monotonic() - started
    print(json.dumps({k: scene[k] for k in ("status", "capture_count", "registered_count", "point_count",
                                            "sub_model_count", "error")}, indent=2))
    checks["worker reconstruction completed"] = scene["status"] == "complete"
    if scene["status"] == "complete":
        for name, url in (("sparse.ply", scene["sparse_ply_url"]), ("frustums.json", scene["frustums_url"]),
                          ("summary.json", scene["summary_url"])):
            status, body = request("GET", url)
            (out / name).write_bytes(body if isinstance(body, bytes) else json.dumps(body).encode())
        summary = json.loads((out / "summary.json").read_text())
        best = summary["models"][summary["best_model"]]
        checks["both devices registered in the largest sub-model"] = set(best["images_per_device"]) == {"cam0", "cam1"}
        print(f"worker run: COLMAP {summary['colmap_version']}, {best['registered_images']}/{summary['num_input_images']} "
              f"registered {best['images_per_device']}, {best['points']} points, "
              f"{best['mean_reprojection_error_px']} px, {elapsed:.0f}s queue-to-complete")
        (out / "stack_result.json").write_text(json.dumps({"scene": scene, "checks": checks,
                                                           "seconds_queue_to_complete": round(elapsed, 1)}, indent=2))
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
