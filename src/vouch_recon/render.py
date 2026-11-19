"""Render a sparse point cloud and its camera frustums to a PNG (no GPU needed).

A small software rasteriser: perspective projection, nearest point wins per pixel,
frustums drawn as lines coloured by device. Good enough for documentation stills and
animations (scripts/make_demo_gif.py builds on the same pieces); use viewer/index.html
for interactive inspection.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PALETTE = [
    (255, 99, 71), (65, 160, 255), (80, 220, 120), (255, 196, 61),
    (190, 120, 255), (255, 120, 200), (0, 210, 210), (240, 240, 240),
]

_PLY_TYPES = {
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
    "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
    "short": "<i2", "ushort": "<u2", "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
}
_SH_C0 = 0.28209479177387814


def read_ply(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Read xyz (+ rgb, or the DC colour of 3D Gaussian splats) from a binary little-endian PLY."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii").splitlines()
    if not any(line.startswith("format binary_little_endian") for line in header):
        raise ValueError("only binary_little_endian PLY files are supported")
    count = int(next(line for line in header if line.startswith("element vertex")).split()[-1])
    fields = [line.split() for line in header if line.startswith("property ")]
    dtype = np.dtype([(f[2], _PLY_TYPES[f[1]]) for f in fields])
    data = np.frombuffer(raw, dtype=dtype, count=count, offset=end)
    xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
    names = data.dtype.names
    if {"red", "green", "blue"} <= set(names):
        rgb = np.stack([data["red"], data["green"], data["blue"]], 1).astype(np.uint8)
    elif {"f_dc_0", "f_dc_1", "f_dc_2"} <= set(names):
        dc = np.stack([data["f_dc_0"], data["f_dc_1"], data["f_dc_2"]], 1)
        rgb = (np.clip(0.5 + _SH_C0 * dc, 0, 1) * 255).astype(np.uint8)
    else:
        rgb = None
    return xyz, rgb


def load_cameras(path: Path) -> list[dict]:
    """Load cameras from a frustums JSON written by ``export.write_frustums``."""
    data = json.loads(Path(path).read_text())
    cams = []
    for c in data["cameras"]:
        cams.append({
            "name": str(c.get("name", "")),
            "position": np.asarray(c["position"], dtype=np.float64),
            "rotation": np.asarray(c["rotation"], dtype=np.float64).reshape(3, 3),
            "device": str(c.get("device", "device")),
            "model": str(c.get("model", "0")),
        })
    return cams


_RAMP = np.array([  # dark blue -> teal -> green -> yellow (perceptually ordered, readable on dark)
    [68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37],
], dtype=np.float64)


def _colormap(values: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(values, [2, 98])
    t = np.clip((values - lo) / max(hi - lo, 1e-9), 0, 1) * (len(_RAMP) - 1)
    i = np.minimum(t.astype(int), len(_RAMP) - 2)
    f = (t - i)[:, None]
    return ((1 - f) * _RAMP[i] + f * _RAMP[i + 1]).astype(np.uint8)


def _look_at(eye, target, up):
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-9:
        right = np.cross(forward, np.array([1.0, 0.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.stack([right, down, forward])  # world -> view rotation (x right, y down, z forward)


@dataclass(frozen=True)
class View:
    """Pinhole view of the scene; view axes are x right, y down, z forward."""

    eye: np.ndarray
    rotation: np.ndarray  # world -> view
    focal: float
    width: int
    height: int

    def project(self, xyz) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates and depth of world points."""
        cam = (np.asarray(xyz) - self.eye) @ self.rotation.T
        z = cam[:, 2]
        uv = np.stack([self.focal * cam[:, 0] / z + self.width / 2, self.focal * cam[:, 1] / z + self.height / 2], 1)
        return uv, z


def crop_points(points, colors, percentile: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Keep points inside the per-axis [p, 100 - p] percentile box.

    Returns the kept points, their colours (grey if none) and the box diagonal, used as the scene extent.
    """
    pts = np.asarray(points, dtype=np.float64)
    lo = np.percentile(pts, percentile, 0)
    hi = np.percentile(pts, 100 - percentile, 0)
    keep = np.all((pts >= lo) & (pts <= hi), axis=1)
    pts = pts[keep]
    cols = np.asarray(colors)[keep] if colors is not None else np.full((len(pts), 3), 200, np.uint8)
    return pts, cols, float(np.linalg.norm(hi - lo))


def scene_up(cameras: list[dict]) -> np.ndarray:
    """Average camera up-vector (image y points down), which holds for handheld captures."""
    if cameras:
        up = -np.mean([c["rotation"][:, 1] for c in cameras], axis=0)
    else:
        up = np.array([0.0, -1.0, 0.0])
    up /= np.linalg.norm(up)
    return up


def height_colors(points: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Colour points by their height along `up`."""
    return _colormap(points @ up)


def orbit_view(center, up, extent: float, width: int, height: int, azimuth_deg: float,
               elevation_deg: float, distance: float, fov_deg: float = 50.0) -> View:
    """A view from `distance` x `extent` away from `center`, at the given azimuth and elevation about `up`."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = np.cross(up, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    direction = math.cos(el) * (math.cos(az) * e1 + math.sin(az) * e2) + math.sin(el) * up
    eye = center + direction * extent * distance
    focal = 0.5 * width / math.tan(math.radians(fov_deg) / 2)
    return View(eye, _look_at(eye, center, up), focal, width, height)


def draw_points(view: View, points: np.ndarray, colors: np.ndarray, point_size: int = 2,
                background=(11, 11, 15)) -> Image.Image:
    """Draw each point as a point_size x point_size square; the nearest point wins each pixel."""
    width, height = view.width, view.height
    img = np.zeros((height, width, 3), np.uint8)
    img[:] = background
    uv, z = view.project(points)
    ok = (z > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    uv, z, c = uv[ok], z[ok], np.asarray(colors)[ok]
    px = uv.astype(np.int64)
    lins, depths, cols_all = [], [], []
    for dy in range(point_size):
        for dx in range(point_size):
            x = np.clip(px[:, 0] + dx, 0, width - 1)
            y = np.clip(px[:, 1] + dy, 0, height - 1)
            lins.append(y * width + x)
            depths.append(z)
            cols_all.append(c)
    lin = np.concatenate(lins)
    order = np.argsort(np.concatenate(depths), kind="stable")  # nearest first
    lin, col = lin[order], np.concatenate(cols_all)[order]
    _, first = np.unique(lin, return_index=True)  # nearest point wins each pixel
    img.reshape(-1, 3)[lin[first]] = col[first]
    return Image.fromarray(img)


_FRUSTUM = np.array([[-1, -0.75, 1.5], [1, -0.75, 1.5], [1, 0.75, 1.5], [-1, 0.75, 1.5]])  # image corners, camera frame


def frustum_lines(view: View, camera: dict, size: float) -> list[list[tuple[float, float]]] | None:
    """2D polylines of a camera frustum `size` deep: apex to the four corners, then the image rectangle.

    Returns None when part of the frustum is behind the view.
    """
    corners = _FRUSTUM * size / 1.5
    world = camera["position"] + corners @ camera["rotation"].T
    uv, z = view.project(np.vstack([camera["position"], world]))
    if np.any(z <= 1e-6):
        return None
    p = [tuple(map(float, q)) for q in uv]
    return [[p[0], p[i]] for i in range(1, 5)] + [[p[1], p[2], p[3], p[4], p[1]]]


def device_colors(cameras: list[dict]) -> dict[str, tuple[int, int, int]]:
    """One palette colour per device, in sorted device order."""
    devices = sorted({cam["device"] for cam in cameras})
    return {d: PALETTE[i % len(PALETTE)] for i, d in enumerate(devices)}


def render(
    points: np.ndarray,
    colors: np.ndarray | None,
    cameras: list[dict],
    out_path: Path,
    width: int = 1600,
    height: int = 1000,
    azimuth_deg: float = 35.0,
    elevation_deg: float = 25.0,
    distance: float = 1.6,
    fov_deg: float = 50.0,
    point_size: int = 2,
    frustum_scale: float = 0.035,
    crop_percentile: float = 1.0,
    background=(11, 11, 15),
    model_filter: str | None = None,
    legend: bool = True,
    color_by: str = "rgb",  # "rgb" (from the PLY) or "height" (colour map along the up axis)
    center_on: str = "points",  # "points" (median point) or "cameras" (median camera centre)
) -> Path:
    if model_filter is not None:
        cameras = [c for c in cameras if c["model"] == model_filter]
    pts, cols, extent = crop_points(points, colors, crop_percentile)
    up = scene_up(cameras)
    if color_by == "height":
        cols = height_colors(pts, up)
    if center_on == "cameras" and cameras:
        center = np.median([c["position"] for c in cameras], axis=0)
    else:
        center = np.median(pts, 0)
    view = orbit_view(center, up, extent, width, height, azimuth_deg, elevation_deg, distance, fov_deg)
    canvas = draw_points(view, pts, cols, point_size, background)
    draw = ImageDraw.Draw(canvas)

    color_of = device_colors(cameras)
    for cam in cameras:
        for line in frustum_lines(view, cam, frustum_scale * extent) or []:
            draw.line(line, fill=color_of[cam["device"]], width=1)

    if legend and color_of:
        y = 16
        for device, color in color_of.items():
            count = sum(1 for cam in cameras if cam["device"] == device)
            draw.rectangle([16, y + 3, 28, y + 15], fill=color)
            draw.text((36, y), f"{device}: {count} cameras", fill=(230, 230, 230))
            y += 22
        draw.text((16, y + 4), f"{len(pts):,} points shown", fill=(160, 160, 160))
    canvas.save(out_path)
    return Path(out_path)
