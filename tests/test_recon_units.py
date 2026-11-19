import json
import math
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from vouch_recon.align import apply, rmse, umeyama
from vouch_recon.colmap import Colmap
from vouch_recon.export import frustums, merge_ply, write_points_ply
from vouch_recon.model import SparseModel, quat_to_rotation
from vouch_recon.pairs import ImageRecord, device_from_name, sequential_pairs, time_window_pairs, write_pairs
from vouch_recon.render import load_cameras, read_ply, render
from vouch_recon.splat import build_command


# -- pairs ------------------------------------------------------------------
def _records():
    recs = []
    for dev, offset in (("cam0", 0.0), ("cam1", 0.02)):
        for i in range(5):
            recs.append(ImageRecord(f"{dev}/{i:03d}.jpg", dev, 100.0 + i + offset))
    return recs


def test_sequential_pairs_stay_within_device():
    pairs = sequential_pairs(_records(), overlap=2)
    assert all(a.split("/")[0] == b.split("/")[0] for a, b in pairs)
    assert ("cam0/000.jpg", "cam0/002.jpg") in pairs and ("cam0/000.jpg", "cam0/003.jpg") not in pairs
    assert len(pairs) == 2 * (4 + 3)


def test_time_window_pairs_cross_devices_only():
    pairs = time_window_pairs(_records(), window_s=0.5)
    assert pairs == {(f"cam0/{i:03d}.jpg", f"cam1/{i:03d}.jpg") for i in range(5)}
    assert len(time_window_pairs(_records(), window_s=1.5)) == 5 + 2 * 4


def test_device_from_name_and_pair_file(tmp_path):
    assert device_from_name("cam1/x.jpg") == "cam1"
    assert device_from_name("phone2_0001.jpg") == "phone2"
    n = write_pairs({("b", "c"), ("a", "b")}, tmp_path / "pairs.txt")
    assert n == 2 and (tmp_path / "pairs.txt").read_text() == "a b\nb c\n"


# -- model + export -----------------------------------------------------------
def _write_model(d: Path, angle_deg=30.0, t=(0.5, -0.2, 2.0)):
    a = math.radians(angle_deg)
    qw, qy = math.cos(a / 2), math.sin(a / 2)  # rotation about y
    (d / "cameras.txt").write_text("# header\n1 SIMPLE_RADIAL 640 480 500 320 240 0.01\n2 PINHOLE 640 480 400 400 320 240\n")
    (d / "images.txt").write_text(
        "# header\n"
        f"1 {qw} 0 {qy} 0 {t[0]} {t[1]} {t[2]} 1 cam0/0001.jpg\n"
        "10 20 1 11 21 -1\n"
        "2 1 0 0 0 0 0 0 2 cam1/0001.jpg\n"
        "\n"  # image without observations
    )
    (d / "points3D.txt").write_text("# header\n1 0 0 5 255 0 0 0.5 1 0\n2 1 1 6 0 255 0 1.5 1 0 2 0 2 0\n")


def test_sparse_model_parsing_and_camera_centre(tmp_path):
    _write_model(tmp_path)
    model = SparseModel.from_text(tmp_path)
    assert len(model.images) == 2 and len(model.points) == 2 and len(model.cameras) == 2
    img = model.images[1]
    assert img.num_observations == 1 and img.device == "cam0" and model.images[2].num_observations == 0
    r = np.array(quat_to_rotation(*img.qvec))
    expected = -r.T @ np.array(img.tvec)
    assert np.allclose(img.center, expected)
    # weighted by track length: (0.5*1 + 1.5*3) / 4
    assert model.mean_reprojection_error() == pytest.approx(1.25)
    assert model.images_per_device() == {"cam0": 1, "cam1": 1}


def test_frustums_and_ply_roundtrip(tmp_path):
    _write_model(tmp_path)
    model = SparseModel.from_text(tmp_path)
    data = frustums({"0": model})
    assert data["devices"] == ["cam0", "cam1"] and len(data["cameras"]) == 2
    cam = data["cameras"][0]
    rot = np.array(cam["rotation"]).reshape(3, 3)
    assert np.allclose(rot @ rot.T, np.eye(3), atol=1e-6)
    ply = write_points_ply(model, tmp_path / "a.ply")
    xyz, rgb = read_ply(ply)
    assert xyz.shape == (2, 3) and rgb[0].tolist() == [255, 0, 0]
    total = merge_ply([ply, ply], tmp_path / "merged.ply")
    assert total == 4 and read_ply(tmp_path / "merged.ply")[0].shape == (4, 3)


# -- alignment ----------------------------------------------------------------
def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(50, 3))
    a = 0.7
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    dst = 2.5 * src @ rot.T + np.array([1.0, -2.0, 0.5])
    s, r, t = umeyama(src, dst)
    assert s == pytest.approx(2.5) and np.allclose(r, rot) and rmse(apply(s, r, t, src), dst) < 1e-9


# -- rendering ------------------------------------------------------------------
def test_render_draws_points_and_frustums(tmp_path):
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(500, 3)) + np.array([0, 0, 5.0])
    cams = [{"position": np.array([x, 0.0, 0.0]), "rotation": np.eye(3), "device": d, "model": "0"}
            for x, d in ((-0.5, "cam0"), (0.5, "cam1"))]
    out = render(pts, None, cams, tmp_path / "r.png", width=320, height=200, point_size=2)
    from PIL import Image

    pix = np.asarray(Image.open(out))
    assert (pix != pix[0, 0]).any(axis=2).sum() > 200


def test_committed_demo_sample_matches_its_metrics():
    sample = Path(__file__).resolve().parents[1] / "docs" / "demo"
    pts, rgb = read_ply(sample / "sparse.ply")
    metrics = json.loads((sample / "eval.json").read_text())
    largest = max(metrics["sub_models"], key=metrics["sub_models"].get)
    cams = [c for c in load_cameras(sample / "frustums.json") if c["model"] == largest]
    per_device = {}
    for c in cams:
        per_device[c["device"]] = per_device.get(c["device"], 0) + 1
    assert rgb is not None and len(pts) == metrics["largest_sub_model"]["points"]
    assert len(cams) == metrics["largest_sub_model"]["registered_images"]
    assert per_device == metrics["largest_sub_model"]["images_per_device"]


# -- COLMAP option detection --------------------------------------------------------
def _fake_colmap(tmp_path: Path, new_flags: bool) -> Colmap:
    gpu_e = "FeatureExtraction.use_gpu" if new_flags else "SiftExtraction.use_gpu"
    gpu_m = "FeatureMatching.use_gpu" if new_flags else "SiftMatching.use_gpu"
    script = tmp_path / ("colmap_new" if new_flags else "colmap_old")
    script.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-h" ]; then echo "COLMAP 3.9.1 -- Structure-from-Motion"; exit 0; fi\n'
        f'if [ "$1" = "feature_extractor" ]; then echo "  --{gpu_e} arg (=1)"; echo "  --SiftExtraction.max_image_size arg (=3200)"; exit 0; fi\n'
        f'echo "  --{gpu_m} arg (=1)"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return Colmap(binary=str(script))


@pytest.mark.parametrize("new_flags", [True, False])
def test_option_names_follow_the_installed_colmap(tmp_path, new_flags):
    colmap = _fake_colmap(tmp_path, new_flags)
    assert colmap.version() == "3.9.1"
    ext = colmap.extraction_options(use_gpu=False, max_image_size=1600, max_num_features=None)
    match = colmap.matching_options("matches_importer", use_gpu=False)
    if new_flags:
        assert ext["FeatureExtraction.use_gpu"] is False and "FeatureMatching.use_gpu" in match
    else:
        assert ext["SiftExtraction.use_gpu"] is False and "SiftMatching.use_gpu" in match
    assert ext["SiftExtraction.max_image_size"] == 1600


# -- external splat trainer ---------------------------------------------------------
def test_splat_command_template_is_quoted():
    cmd = build_command("ns-train splatfacto --data {scene_dir} --output-dir {output_dir}",
                        Path("/tmp/my scene"), Path("/tmp/out"))
    assert cmd == ["ns-train", "splatfacto", "--data", "/tmp/my scene", "--output-dir", "/tmp/out"]
    with pytest.raises(ValueError):
        build_command("ns-train {scene_dir}", Path("a"), Path("b"))
