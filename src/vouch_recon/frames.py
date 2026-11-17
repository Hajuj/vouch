"""Turn device videos into per-device image folders for SfM.

Images are written to ``<out_dir>/<device>/<device>_<NNNNN>.jpg``. One folder per
device lets COLMAP estimate one set of intrinsics per device
(``ImageReader.single_camera_per_folder``).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def extract_frames(
    video: Path,
    out_dir: Path,
    device: str,
    fps: float = 3.0,
    quality: int = 2,
    start: float | None = None,
    end: float | None = None,
) -> list[Path]:
    """Sample ``fps`` frames per second from ``video`` with ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")
    target = Path(out_dir) / device
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob(f"{device}_*.jpg"):
        old.unlink()
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(video)]
    if end is not None:
        cmd += ["-t", f"{end - (start or 0.0):.3f}"]
    cmd += ["-vf", f"fps={fps}", "-q:v", str(quality), str(target / f"{device}_%05d.jpg")]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr[-2000:]}")
    return sorted(target.glob(f"{device}_*.jpg"))
