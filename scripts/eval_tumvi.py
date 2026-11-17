"""Compare an SfM reconstruction of the demo capture set with the dataset's ground truth.

Reports, for the largest sub-model:

* camera-centre error against motion capture after a similarity (Sim3) alignment
  (SfM has no metric scale; the alignment estimates scale, rotation, translation),
* per-device intrinsics against the published calibration,
* the recovered offset between the two devices at the same timestamp against the
  calibrated stereo baseline. SfM is not told that the two cameras are rigidly
  mounted, so this checks whether both devices land in one consistent frame.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from vouch_recon.align import apply, rmse, umeyama
from vouch_recon.model import SparseModel


def rotation_angle_deg(r: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", default="outputs/demo")
    ap.add_argument("--truth", default="data/demo/ground_truth.json")
    ap.add_argument("--camchain", default="data/tumvi/dataset-room4_512_16/dso/camchain.yaml")
    ap.add_argument("--out", help="write the metrics as JSON here (default <workspace>/eval.json)")
    args = ap.parse_args()

    ws = Path(args.workspace)
    summary = json.loads((ws / "summary.json").read_text())
    best = summary["best_model"]
    model = SparseModel.from_text(ws / "sparse_txt" / best)
    truth = json.loads(Path(args.truth).read_text())

    names = sorted(n for n in (img.name for img in model.images.values()) if n in truth["images"])
    by_name = {img.name: img for img in model.images.values()}
    est = np.array([by_name[n].center for n in names])
    ref = np.array([truth["images"][n] for n in names])
    scale, rot, trans = umeyama(est, ref)
    aligned = apply(scale, rot, trans, est)
    err = np.linalg.norm(aligned - ref, axis=1)
    per_device = {}
    for dev in sorted({by_name[n].device for n in names}):
        idx = [i for i, n in enumerate(names) if by_name[n].device == dev]
        per_device[dev] = {"images": len(idx), "rmse_m": round(rmse(aligned[idx], ref[idx]), 4)}

    # Intrinsics: OPENCV_FISHEYE params = fx, fy, cx, cy, k1..k4
    intrinsics = {}
    cam_of_device = {}
    for img in model.images.values():
        cam_of_device.setdefault(img.device, img.camera_id)
    for dev, cam_id in sorted(cam_of_device.items()):
        cam = model.cameras[cam_id]
        cal = truth["cameras"][dev]
        fx, fy, cx, cy = cam.params[:4]
        intrinsics[dev] = {
            "model": cam.model,
            "estimated": {"fx": round(fx, 2), "fy": round(fy, 2), "cx": round(cx, 2), "cy": round(cy, 2)},
            "calibrated": {k: round(cal[k], 2) for k in ("fx", "fy", "cx", "cy")},
            "focal_error_pct": round(100 * abs(fx - cal["fx"]) / cal["fx"], 2),
            "principal_point_offset_px": round(math.hypot(cx - cal["cx"], cy - cal["cy"]), 2),
        }

    # Cross-device consistency at identical timestamps
    stamps = {}
    for n in names:
        dev, stamp = n.split("/", 1)
        stamps.setdefault(stamp, {})[dev] = by_name[n]
    baselines, rel_rot_err = [], []
    cal_baseline, cal_rel_rot = _calibrated_stereo(Path(args.camchain))
    for pair in stamps.values():
        if "cam0" in pair and "cam1" in pair:
            c0, c1 = np.array(pair["cam0"].center), np.array(pair["cam1"].center)
            baselines.append(scale * np.linalg.norm(c1 - c0))
            r0 = np.array(pair["cam0"].rotation_world_to_cam)
            r1 = np.array(pair["cam1"].rotation_world_to_cam)
            rel = r1 @ r0.T
            rel_rot_err.append(rotation_angle_deg(rel @ cal_rel_rot.T))
    baselines = np.array(baselines)

    metrics = {
        "dataset": "TUM VI room4 512 (CC BY 4.0), cam0 + cam1, frames selected by prepare_demo_frames.py",
        "colmap_version": summary["colmap_version"],
        "input_images": summary["num_input_images"],
        "sub_models": {k: v["registered_images"] for k, v in summary["models"].items()},
        "largest_sub_model": {
            "registered_images": len(model.images),
            "images_per_device": model.images_per_device(),
            "points": len(model.points),
            "mean_reprojection_error_px": round(model.mean_reprojection_error() or float("nan"), 3),
        },
        "camera_centre_error_vs_mocap": {
            "alignment": "Sim3 (Umeyama) over all registered images",
            "estimated_scale_m_per_unit": round(scale, 5),
            "rmse_m": round(float(np.sqrt((err ** 2).mean())), 4),
            "median_m": round(float(np.median(err)), 4),
            "max_m": round(float(err.max()), 4),
            "per_device": per_device,
        },
        "intrinsics_vs_calibration": intrinsics,
        "cross_device_consistency": {
            "timestamps_with_both_devices": int(len(baselines)),
            "calibrated_baseline_m": round(cal_baseline, 4),
            "recovered_baseline_median_m": round(float(np.median(baselines)), 4) if len(baselines) else None,
            "recovered_baseline_abs_error_median_m": round(float(np.median(np.abs(baselines - cal_baseline))), 4) if len(baselines) else None,
            "relative_rotation_error_median_deg": round(float(np.median(rel_rot_err)), 3) if rel_rot_err else None,
        },
    }
    out = Path(args.out) if args.out else ws / "eval.json"
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def _calibrated_stereo(camchain: Path):
    """Baseline length and rotation cam0 -> cam1 from the published calibration."""
    import re

    text = camchain.read_text()
    block = text.split("T_cn_cnm1:")[1]
    rows = re.findall(r"- \[([^\]]+)\]", block)[:4]
    t = np.array([[float(v) for v in r.split(",")] for r in rows])  # maps cam0 coords -> cam1 coords
    return float(np.linalg.norm(t[:3, 3])), t[:3, :3]


if __name__ == "__main__":
    main()
