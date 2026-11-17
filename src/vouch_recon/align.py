"""Similarity alignment between two sets of corresponding 3D points (Umeyama, 1991).

Used to compare SfM camera centres (arbitrary frame and scale) with reference
positions such as motion-capture ground truth.
"""

from __future__ import annotations

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Return (s, R, t) minimising ||dst - (s R src + t)||^2 over corresponding rows."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3 or len(src) < 3:
        raise ValueError("need two (N, 3) arrays with N >= 3")
    mu_src, mu_dst = src.mean(0), dst.mean(0)
    a, b = src - mu_src, dst - mu_dst
    cov = b.T @ a / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2, 2] = -1
    rot = u @ sign @ vt
    var_src = (a ** 2).sum() / len(src)
    scale = float(np.trace(np.diag(d) @ sign) / var_src) if with_scale else 1.0
    trans = mu_dst - scale * rot @ mu_src
    return scale, rot, trans


def apply(scale: float, rot: np.ndarray, trans: np.ndarray, points: np.ndarray) -> np.ndarray:
    return scale * (np.asarray(points) @ rot.T) + trans


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(((np.asarray(a) - np.asarray(b)) ** 2).sum(1).mean()))
