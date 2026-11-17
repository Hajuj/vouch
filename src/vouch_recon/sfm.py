"""Structure-from-Motion over images from several devices, orchestrated around COLMAP.

Pipeline (each step is skipped when its output already exists, so a run can be
resumed or a single step re-run):

1. ``features``: SIFT on CPU or GPU. One camera (intrinsics) per device folder.
2. ``match``:
   * ``pairs`` (default when timestamps are known): sequential pairs per device
     plus cross-device pairs within a time window, via ``matches_importer``;
   * ``sequential``: COLMAP's sequential matcher, optional vocabulary-tree loop
     detection;
   * ``exhaustive``: all pairs (quadratic; fine for a few hundred images).
3. ``map``: incremental mapping. COLMAP may return several disconnected
   sub-models when cross-image links are weak. All are kept and summarised.
4. ``export``: every sub-model to text, the largest to ``sparse.ply``, camera
   poses of all sub-models to ``frustums.json``, numbers to ``summary.json``.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .colmap import Colmap
from .export import write_frustums, write_points_ply
from .model import SparseModel
from .pairs import ImageRecord, records_from_tree, sequential_pairs, time_window_pairs, write_pairs

log = logging.getLogger(__name__)

STEPS = ("features", "match", "map", "export")


@dataclass
class SfmOptions:
    camera_model: str = "SIMPLE_RADIAL"
    per_device_intrinsics: bool = True
    focal_length_factor: float | None = None  # prior: focal = factor * max(width, height)
    max_image_size: int | None = 1600
    max_num_features: int | None = None
    matcher: str = "auto"  # auto | pairs | sequential | exhaustive
    sequential_overlap: int = 10
    pair_window_s: float = 1.0
    vocab_tree: Path | None = None
    use_gpu: bool = False
    num_threads: int = -1


@dataclass
class SfmResult:
    workspace: Path
    colmap_version: str
    matcher: str
    num_input_images: int
    num_pairs: int | None
    models: dict[str, dict] = field(default_factory=dict)
    best_model: str | None = None
    sparse_ply: Path | None = None
    frustums: Path | None = None
    timings_s: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("workspace", "sparse_ply", "frustums"):
            d[k] = str(d[k]) if d[k] is not None else None
        return d


def run_sfm(
    image_root: Path,
    workspace: Path,
    options: SfmOptions | None = None,
    records: list[ImageRecord] | None = None,
    colmap: Colmap | None = None,
    steps: tuple[str, ...] = STEPS,
    force: bool = False,
) -> SfmResult:
    options = options or SfmOptions()
    colmap = colmap or Colmap()
    if not colmap.available():
        raise RuntimeError(f"COLMAP binary '{colmap.binary}' not found (set COLMAP_BIN or install COLMAP)")
    image_root = Path(image_root).resolve()
    workspace = Path(workspace).resolve()
    if force and workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    log_path = workspace / "colmap.log"
    database = workspace / "database.db"
    sparse_dir = workspace / "sparse"

    records = records if records is not None else records_from_tree(image_root)
    if len(records) < 3:
        raise ValueError(f"need at least 3 images, found {len(records)}")
    timed = all(r.timestamp is not None for r in records)
    matcher = options.matcher if options.matcher != "auto" else ("pairs" if timed else "sequential")
    result = SfmResult(workspace, colmap.version(), matcher, len(records), None)

    # Only the listed images are used, even if the folder holds more.
    image_list = workspace / "image_list.txt"
    image_list.write_text("\n".join(sorted(r.name for r in records)) + "\n")

    def timed_step(name, fn):
        start = time.monotonic()
        fn()
        result.timings_s[name] = round(time.monotonic() - start, 2)

    if "features" in steps and not (workspace / ".features.done").exists():
        def features():
            if database.exists():
                database.unlink()
            opts = {
                "database_path": database,
                "image_path": image_root,
                "image_list_path": image_list,
                "ImageReader.camera_model": options.camera_model,
                "ImageReader.single_camera_per_folder": options.per_device_intrinsics,
            }
            if options.focal_length_factor:
                opts["ImageReader.default_focal_length_factor"] = options.focal_length_factor
            opts.update(colmap.extraction_options(
                use_gpu=options.use_gpu, max_image_size=options.max_image_size,
                max_num_features=options.max_num_features, num_threads=options.num_threads))
            colmap.run("feature_extractor", opts, log_path)
            (workspace / ".features.done").touch()
        timed_step("features", features)

    if "match" in steps and not (workspace / ".match.done").exists():
        def match():
            if matcher == "pairs":
                pairs = sequential_pairs(records, options.sequential_overlap)
                if timed:
                    pairs |= time_window_pairs(records, options.pair_window_s)
                result.num_pairs = write_pairs(pairs, workspace / "pairs.txt")
                opts = {"database_path": database, "match_list_path": workspace / "pairs.txt", "match_type": "pairs"}
                opts.update(colmap.matching_options("matches_importer", use_gpu=options.use_gpu,
                                                    num_threads=options.num_threads))
                colmap.run("matches_importer", opts, log_path)
            elif matcher == "sequential":
                opts = {"database_path": database, "SequentialMatching.overlap": options.sequential_overlap}
                if options.vocab_tree:
                    opts["SequentialMatching.loop_detection"] = True
                    opts["SequentialMatching.vocab_tree_path"] = options.vocab_tree
                opts.update(colmap.matching_options("sequential_matcher", use_gpu=options.use_gpu,
                                                    num_threads=options.num_threads))
                colmap.run("sequential_matcher", opts, log_path)
            elif matcher == "exhaustive":
                opts = {"database_path": database}
                opts.update(colmap.matching_options("exhaustive_matcher", use_gpu=options.use_gpu,
                                                    num_threads=options.num_threads))
                colmap.run("exhaustive_matcher", opts, log_path)
            else:
                raise ValueError(f"unknown matcher: {matcher}")
            (workspace / ".match.done").touch()
        timed_step("match", match)

    if "map" in steps and not (workspace / ".map.done").exists():
        def mapper():
            if sparse_dir.exists():
                shutil.rmtree(sparse_dir)
            sparse_dir.mkdir()
            # The database only holds the listed images, so the mapper needs no list.
            opts = {"database_path": database, "image_path": image_root, "output_path": sparse_dir}
            threads = colmap.first_supported("mapper", "Mapper.num_threads")
            if threads:
                opts[threads] = options.num_threads
            colmap.run("mapper", opts, log_path)
            (workspace / ".map.done").touch()
        timed_step("map", mapper)

    if "export" in steps:
        def export():
            models = _load_models(colmap, sparse_dir, workspace / "sparse_txt", log_path)
            result.models = {k: m.summary() for k, m in models.items()}
            if models:
                result.best_model = max(models, key=lambda k: len(models[k].images))
                result.sparse_ply = write_points_ply(models[result.best_model], workspace / "sparse.ply")
                result.frustums = write_frustums(models, workspace / "frustums.json")
        timed_step("export", export)

    (workspace / "summary.json").write_text(json.dumps(result.to_dict(), indent=2))
    return result


def _load_models(colmap: Colmap, sparse_dir: Path, txt_root: Path, log_path: Path) -> dict[str, SparseModel]:
    models: dict[str, SparseModel] = {}
    if not sparse_dir.exists():
        return models
    if txt_root.exists():
        shutil.rmtree(txt_root)
    for sub in sorted((p for p in sparse_dir.iterdir() if p.is_dir()), key=lambda p: int(p.name) if p.name.isdigit() else p.name):
        if not ((sub / "images.bin").exists() or (sub / "images.txt").exists()):
            continue
        out = txt_root / sub.name
        out.mkdir(parents=True)
        colmap.run("model_converter", {"input_path": sub, "output_path": out, "output_type": "TXT"}, log_path)
        models[sub.name] = SparseModel.from_text(out)
    return models
