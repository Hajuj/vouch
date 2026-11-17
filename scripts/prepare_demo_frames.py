"""Turn the TUM VI room4 sequence into a small two-device capture set.

* Frames: every ``--every``-th frame (default 20, i.e. 1 Hz) of both cameras,
  keeping only frames where the camera's optical axis is at most ``--max-tilt-down``
  degrees below the horizon. In this handheld sequence the operator's shoes enter
  the fisheye's field of view when the rig points down; those frames are dropped.
* Images: 16-bit PNG -> 8-bit JPEG in ``<out>/images/<device>/<timestamp_ns>.jpg``.
* Metadata (``captures.json``): capture time from the dataset timestamps; position,
  heading and pitch/roll derived from the motion-capture poses. The dataset has no
  GPS: local metres are mapped onto a placeholder origin (0, 0) so the server's
  geographic queries have something to work with. These values are synthetic.
* Ground truth (``ground_truth.json``): camera centres in the motion-capture frame
  and the published calibration, used by ``eval_tumvi.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

METRES_PER_DEGREE = 111_320.0
DEVICES = ("cam0", "cam1")


def quat_to_rot(w, x, y, z):
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def read_camchain(path: Path) -> dict:
    """Minimal reader for the kalibr camchain.yaml shipped with the dataset."""
    text = path.read_text()
    out = {}
    for cam in DEVICES:
        block = text.split(f"{cam}:")[1].split("\ncam")[0]
        rows = re.findall(r"- \[([^\]]+)\]", block.split("T_cam_imu:")[1])[:4]
        t_cam_imu = np.array([[float(v) for v in r.split(",")] for r in rows])
        intr = [float(v) for v in re.search(r"intrinsics: \[([^\]]+)\]", block).group(1).split(",")]
        dist = [float(v) for v in re.search(r"distortion_coeffs: \[([^\]]+)\]", block, re.S).group(1).split(",")]
        out[cam] = {"T_cam_imu": t_cam_imu, "intrinsics": intr, "distortion": dist}
    return out


def read_mocap(path: Path):
    data = np.loadtxt(path, delimiter=",", comments="#")
    return data[:, 0].astype(np.int64), data[:, 1:4], data[:, 4:8]  # t_ns, p (m), q (w, x, y, z)


def interpolate_pose(t_ns, ts, ps, qs):
    i = int(np.searchsorted(ts, t_ns))
    if i <= 0 or i >= len(ts):
        return None
    t0, t1 = ts[i - 1], ts[i]
    if t1 - t0 > 50_000_000:  # gap > 50 ms: no ground truth here
        return None
    a = (t_ns - t0) / (t1 - t0)
    p = (1 - a) * ps[i - 1] + a * ps[i]
    q0, q1 = qs[i - 1], qs[i]
    if np.dot(q0, q1) < 0:
        q1 = -q1
    q = (1 - a) * q0 + a * q1
    return p, quat_to_rot(*(q / np.linalg.norm(q)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sequence", default="data/tumvi/dataset-room4_512_16")
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--max-tilt-down", type=float, default=10.0, help="degrees below the horizon")
    args = ap.parse_args()

    seq, out = Path(args.sequence), Path(args.out)
    calib = read_camchain(seq / "dso" / "camchain.yaml")
    ts, ps, qs = read_mocap(seq / "mav0" / "mocap0" / "data.csv")
    stamps = sorted(int(p.stem) for p in (seq / "mav0" / "cam0" / "data").glob("*.png"))
    up = np.array([0.0, 0.0, 1.0])  # motion-capture frame is z-up (accelerometer at rest reads +z)

    captures, truth = [], {"frame": "motion-capture world, metres", "cameras": {}, "images": {}}
    for cam in DEVICES:
        fx, fy, cx, cy = calib[cam]["intrinsics"]
        truth["cameras"][cam] = {"model": "equidistant fisheye", "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                                 "distortion": calib[cam]["distortion"]}
    kept = dropped = 0
    for t_ns in stamps[:: args.every]:
        pose = interpolate_pose(t_ns, ts, ps, qs)
        if pose is None:
            continue
        p_w_i, r_w_i = pose
        centres, axes = {}, {}
        for cam in DEVICES:
            t_i_c = np.linalg.inv(calib[cam]["T_cam_imu"])
            r_w_c = r_w_i @ t_i_c[:3, :3]
            centres[cam] = p_w_i + r_w_i @ t_i_c[:3, 3]
            axes[cam] = r_w_c
        optical = axes["cam0"][:, 2]
        elevation = math.degrees(math.asin(float(np.clip(optical @ up, -1, 1))))
        if elevation < -args.max_tilt_down:
            dropped += 1
            continue
        kept += 1
        captured_at = datetime.fromtimestamp(t_ns // 1_000_000_000, tz=timezone.utc).replace(
            microsecond=(t_ns % 1_000_000_000) // 1000)
        for cam in DEVICES:
            src = seq / "mav0" / cam / "data" / f"{t_ns}.png"
            if not src.exists():
                continue
            rel = f"{cam}/{t_ns}.jpg"
            dst = out / "images" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            pixels = np.asarray(Image.open(src), dtype=np.uint16)
            Image.fromarray((pixels >> 8).astype(np.uint8), mode="L").save(dst, quality=95)

            r_w_c, c = axes[cam], centres[cam]
            fwd, cam_up = r_w_c[:, 2], -r_w_c[:, 1]
            heading = (math.degrees(math.atan2(fwd[0], fwd[1])) + 360.0) % 360.0  # x east, y north (placeholder)
            pitch = math.degrees(math.asin(float(np.clip(fwd @ up, -1, 1))))
            horiz_right = np.cross(fwd, up)
            roll = math.degrees(math.atan2(float(cam_up @ horiz_right), float(cam_up @ up))) if np.linalg.norm(horiz_right) > 1e-6 else 0.0
            captures.append({
                "image": rel, "device": cam, "timestamp": t_ns / 1e9,
                "captured_at": captured_at.isoformat().replace("+00:00", "Z"),
                "lat": round(c[1] / METRES_PER_DEGREE, 9), "lon": round(c[0] / METRES_PER_DEGREE, 9),
                "altitude": round(float(c[2]), 4), "heading": round(heading, 3),
                "pitch": round(pitch, 3), "roll": round(roll, 3), "yaw": round(heading, 3),
            })
            truth["images"][rel] = [round(float(v), 6) for v in c]

    (out / "captures.json").write_text(json.dumps({
        "source": "TUM VI room4 (CC BY 4.0); position/heading/pitch/roll derived from motion capture; "
                  "lat/lon are local metres on a placeholder origin, not GPS",
        "captures": captures,
    }, indent=1))
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    print(f"kept {kept} timestamps x {len(DEVICES)} cameras = {len(captures)} images; "
          f"dropped {dropped} tilted down more than {args.max_tilt_down} deg -> {out}")


if __name__ == "__main__":
    main()
