"""Export camera poses and points for viewers and downstream tools."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from .model import SparseModel


def frustums(models: dict[str, SparseModel]) -> dict:
    """Camera poses of one or more sub-models as plain JSON.

    Each camera: centre (world), camera-to-world rotation (3x3, row-major),
    device, sub-model id and intrinsics. Sub-models do not share a coordinate frame.
    """
    cameras = []
    for model_id, model in models.items():
        for image in sorted(model.images.values(), key=lambda i: i.name):
            cam = model.cameras[image.camera_id]
            rot = image.rotation_cam_to_world
            cameras.append({
                "name": image.name,
                "device": image.device,
                "model": model_id,
                "position": [round(v, 6) for v in image.center],
                "rotation": [round(v, 8) for row in rot for v in row],
                "intrinsics": {"model": cam.model, "width": cam.width, "height": cam.height,
                               "params": [round(p, 6) for p in cam.params]},
            })
    devices = sorted({c["device"] for c in cameras})
    return {"version": 1, "devices": devices, "cameras": cameras}


def write_frustums(models: dict[str, SparseModel], path: Path) -> Path:
    Path(path).write_text(json.dumps(frustums(models), indent=1))
    return Path(path)


def write_points_ply(model: SparseModel, path: Path) -> Path:
    """Binary little-endian PLY with xyz (float32) and rgb (uint8)."""
    points = list(model.points.values())
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with open(path, "wb") as fh:
        fh.write(header)
        for p in points:
            fh.write(struct.pack("<fffBBB", *p.xyz, *p.rgb))
    return Path(path)


def merge_ply(inputs: list[Path], output: Path) -> int:
    """Concatenate xyz+rgb PLYs (e.g. several sub-models) for a quick look.

    No registration happens: sub-models keep their own frames.
    """
    bodies, total = [], 0
    for path in inputs:
        raw = Path(path).read_bytes()
        end = raw.index(b"end_header\n") + len(b"end_header\n")
        header = raw[:end].decode("ascii")
        count = int(next(line for line in header.splitlines() if line.startswith("element vertex")).split()[-1])
        bodies.append(raw[end:])
        total += count
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {total}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    with open(output, "wb") as fh:
        fh.write(header)
        for body in bodies:
            fh.write(body)
    return total
