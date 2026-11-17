"""Runs COLMAP on a slice of the public demo capture set.

Needs the COLMAP binary and the prepared demo data (scripts/run_demo.sh, or
scripts/fetch_demo_data.sh + scripts/prepare_demo_frames.py). Skipped otherwise.
"""

import json
import os
from pathlib import Path

import pytest

from vouch_recon.colmap import Colmap
from vouch_recon.pairs import load_manifest
from vouch_recon.sfm import SfmOptions, run_sfm

DEMO = Path(os.environ.get("VOUCH_DEMO_DIR", Path(__file__).resolve().parents[1] / "data" / "demo"))

pytestmark = pytest.mark.integration


@pytest.mark.skipif(not Colmap().available(), reason="COLMAP not installed")
@pytest.mark.skipif(not (DEMO / "captures.json").exists(), reason="demo data not prepared")
def test_two_devices_register_into_one_model(tmp_path):
    records = load_manifest(DEMO / "captures.json")
    stamps = sorted({r.timestamp for r in records})[:30]
    subset = [r for r in records if r.timestamp in stamps]
    result = run_sfm(DEMO / "images", tmp_path / "ws", SfmOptions(
        camera_model="OPENCV_FISHEYE", focal_length_factor=0.37, max_image_size=512), records=subset)
    best = result.models[result.best_model]
    assert best["registered_images"] >= 0.8 * len(subset)
    assert set(best["images_per_device"]) == {"cam0", "cam1"}
    assert best["mean_reprojection_error_px"] < 1.5
    frustums = json.loads(Path(result.frustums).read_text())
    assert {c["device"] for c in frustums["cameras"]} == {"cam0", "cam1"}
