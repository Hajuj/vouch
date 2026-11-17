"""Read COLMAP sparse models exported as text (``cameras.txt``, ``images.txt``, ``points3D.txt``).

Pose convention (COLMAP): ``x_cam = R(q) @ x_world + t``. The camera centre in
world coordinates is ``C = -R^T t`` and the camera-to-world rotation is ``R^T``.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .pairs import device_from_name


def quat_to_rotation(qw: float, qx: float, qy: float, qz: float) -> list[list[float]]:
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = (v / n for v in (qw, qx, qy, qz))
    return [
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ]


def _transpose(m):
    return [list(row) for row in zip(*m)]


def _matvec(m, v):
    return [sum(m[i][k] * v[k] for k in range(3)) for i in range(3)]


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: list[float]


@dataclass
class Image:
    id: int
    qvec: tuple[float, float, float, float]
    tvec: tuple[float, float, float]
    camera_id: int
    name: str
    num_observations: int = 0

    @property
    def rotation_world_to_cam(self) -> list[list[float]]:
        return quat_to_rotation(*self.qvec)

    @property
    def rotation_cam_to_world(self) -> list[list[float]]:
        return _transpose(self.rotation_world_to_cam)

    @property
    def center(self) -> list[float]:
        return [-c for c in _matvec(self.rotation_cam_to_world, self.tvec)]

    @property
    def device(self) -> str:
        return device_from_name(self.name)


@dataclass
class Point3D:
    id: int
    xyz: tuple[float, float, float]
    rgb: tuple[int, int, int]
    error: float
    track_length: int


@dataclass
class SparseModel:
    cameras: dict[int, Camera] = field(default_factory=dict)
    images: dict[int, Image] = field(default_factory=dict)
    points: dict[int, Point3D] = field(default_factory=dict)

    @classmethod
    def from_text(cls, directory: Path) -> "SparseModel":
        directory = Path(directory)
        model = cls()
        for line in _content_lines(directory / "cameras.txt"):
            parts = line.split()
            cam = Camera(int(parts[0]), parts[1], int(parts[2]), int(parts[3]), [float(p) for p in parts[4:]])
            model.cameras[cam.id] = cam
        lines = iter(_content_lines(directory / "images.txt", keep_blank=True))
        for header in lines:
            if not header.strip():
                continue
            parts = header.split()
            points_line = next(lines, "")
            ids = points_line.split()[2::3]
            image = Image(
                id=int(parts[0]),
                qvec=tuple(float(p) for p in parts[1:5]),
                tvec=tuple(float(p) for p in parts[5:8]),
                camera_id=int(parts[8]),
                name=" ".join(parts[9:]),
                num_observations=sum(1 for i in ids if i != "-1"),
            )
            model.images[image.id] = image
        for line in _content_lines(directory / "points3D.txt"):
            parts = line.split()
            point = Point3D(
                id=int(parts[0]),
                xyz=(float(parts[1]), float(parts[2]), float(parts[3])),
                rgb=(int(parts[4]), int(parts[5]), int(parts[6])),
                error=float(parts[7]),
                track_length=(len(parts) - 8) // 2,
            )
            model.points[point.id] = point
        return model

    # -- summaries ---------------------------------------------------------
    def images_per_device(self) -> dict[str, int]:
        return dict(sorted(Counter(img.device for img in self.images.values()).items()))

    def mean_reprojection_error(self) -> float | None:
        """Mean residual over all observations (per-point errors weighted by track length)."""
        total = sum(p.track_length for p in self.points.values())
        if not total:
            return None
        return sum(p.error * p.track_length for p in self.points.values()) / total

    def mean_track_length(self) -> float | None:
        if not self.points:
            return None
        return sum(p.track_length for p in self.points.values()) / len(self.points)

    def summary(self) -> dict:
        err = self.mean_reprojection_error()
        track = self.mean_track_length()
        return {
            "registered_images": len(self.images),
            "points": len(self.points),
            "images_per_device": self.images_per_device(),
            "cameras": {
                str(c.id): {"model": c.model, "width": c.width, "height": c.height, "params": c.params}
                for c in self.cameras.values()
            },
            "mean_reprojection_error_px": round(err, 4) if err is not None else None,
            "mean_track_length": round(track, 3) if track is not None else None,
        }


def _content_lines(path: Path, keep_blank: bool = False) -> list[str]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("#"):
                continue
            if not keep_blank and not line.strip():
                continue
            out.append(line)
    return out
