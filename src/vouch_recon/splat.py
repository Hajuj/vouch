"""Hand a reconstruction to an external 3D Gaussian Splatting trainer.

No trainer is bundled. ``prepare_scene`` writes the layout most trainers read
(``images/`` + ``sparse/0`` with undistorted pinhole cameras); ``train`` runs a
command template you configure, for example:

    nerfstudio:  ns-train splatfacto --data {scene_dir} --output-dir {output_dir} colmap --colmap-path sparse/0
    gsplat:      python <gsplat>/examples/simple_trainer.py default --data_dir {scene_dir} --result_dir {output_dir}

Both need a CUDA GPU. Check each trainer's licence before commercial use.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

from .colmap import Colmap


def prepare_scene(image_root: Path, sparse_model: Path, scene_dir: Path, colmap: Colmap | None = None,
                  max_image_size: int = 1600) -> Path:
    """Undistort one sparse sub-model into ``scene_dir/{images,sparse/0}``."""
    colmap = colmap or Colmap()
    scene_dir = Path(scene_dir)
    if scene_dir.exists():
        shutil.rmtree(scene_dir)
    scene_dir.mkdir(parents=True)
    colmap.run("image_undistorter", {
        "image_path": image_root,
        "input_path": sparse_model,
        "output_path": scene_dir,
        "output_type": "COLMAP",
        "max_image_size": max_image_size,
    })
    sparse = scene_dir / "sparse"
    target = sparse / "0"
    target.mkdir(parents=True, exist_ok=True)
    for f in list(sparse.iterdir()):
        if f.is_file():
            f.rename(target / f.name)
    return scene_dir


def build_command(template: str, scene_dir: Path, output_dir: Path) -> list[str]:
    if "{scene_dir}" not in template or "{output_dir}" not in template:
        raise ValueError("template must contain {scene_dir} and {output_dir}")
    formatted = template.format(scene_dir=shlex.quote(str(scene_dir)), output_dir=shlex.quote(str(output_dir)))
    return shlex.split(formatted)


def train(scene_dir: Path, output_dir: Path, template: str | None = None) -> int:
    template = template or os.environ.get("VOUCH_SPLAT_COMMAND", "")
    if not template:
        raise RuntimeError("no trainer configured: set VOUCH_SPLAT_COMMAND or pass --command")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return subprocess.run(build_command(template, scene_dir, output_dir)).returncode
