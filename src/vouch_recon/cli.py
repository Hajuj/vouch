"""Command line: ``vouch-recon frames|sfm|render|prepare-splat|train-splat``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _cmd_frames(args) -> int:
    from .frames import extract_frames

    paths = extract_frames(Path(args.video), Path(args.out), args.device, fps=args.fps,
                           start=args.start, end=args.end)
    print(f"{len(paths)} frames -> {Path(args.out) / args.device}")
    return 0


def _cmd_sfm(args) -> int:
    from .pairs import load_manifest
    from .sfm import SfmOptions, run_sfm

    options = SfmOptions(
        camera_model=args.camera_model,
        per_device_intrinsics=not args.shared_intrinsics,
        focal_length_factor=args.focal_length_factor,
        max_image_size=args.max_image_size,
        max_num_features=args.max_num_features,
        matcher=args.matcher,
        sequential_overlap=args.overlap,
        pair_window_s=args.pair_window,
        vocab_tree=Path(args.vocab_tree) if args.vocab_tree else None,
        use_gpu=args.gpu,
    )
    records = load_manifest(Path(args.manifest)) if args.manifest else None
    result = run_sfm(Path(args.images), Path(args.out), options, records=records, force=args.force)
    print(json.dumps({k: result.to_dict()[k] for k in ("colmap_version", "matcher", "num_input_images",
                                                       "num_pairs", "best_model", "timings_s")}, indent=2))
    for model_id, summary in result.models.items():
        print(f"sub-model {model_id}: {summary['registered_images']} images "
              f"{summary['images_per_device']}, {summary['points']} points, "
              f"reprojection error {summary['mean_reprojection_error_px']} px")
    return 0 if result.best_model is not None else 1


def _cmd_render(args) -> int:
    from .render import load_cameras, read_ply, render

    xyz, rgb = read_ply(Path(args.ply))
    cameras = load_cameras(Path(args.frustums)) if args.frustums else []
    width, height = (int(v) for v in args.size.lower().split("x"))
    render(xyz, rgb, cameras, Path(args.out), width=width, height=height,
           azimuth_deg=args.azimuth, elevation_deg=args.elevation, distance=args.distance,
           point_size=args.point_size, model_filter=args.model, legend=not args.no_legend,
           color_by=args.color_by, frustum_scale=args.frustum_scale, center_on=args.center_on,
           crop_percentile=args.crop_percentile)
    print(f"wrote {args.out}")
    return 0


def _cmd_prepare_splat(args) -> int:
    from .splat import prepare_scene

    scene = prepare_scene(Path(args.images), Path(args.model), Path(args.scene_dir),
                          max_image_size=args.max_image_size)
    print(f"scene ready for an external trainer: {scene}")
    return 0


def _cmd_train_splat(args) -> int:
    from .splat import train

    return train(Path(args.scene_dir), Path(args.output_dir), args.command)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vouch-recon", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("frames", help="sample frames from one device's video")
    p.add_argument("video")
    p.add_argument("--device", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=3.0)
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.set_defaults(fn=_cmd_frames)

    p = sub.add_parser("sfm", help="run COLMAP SfM over <images>/<device>/... folders")
    p.add_argument("--images", required=True, help="image root; one sub-folder per device")
    p.add_argument("--out", required=True, help="workspace directory")
    p.add_argument("--manifest", help="JSON list of {image, device, timestamp} (enables time-window pairs)")
    p.add_argument("--camera-model", default="SIMPLE_RADIAL")
    p.add_argument("--shared-intrinsics", action="store_true", help="one camera for all images")
    p.add_argument("--focal-length-factor", type=float)
    p.add_argument("--max-image-size", type=int, default=1600)
    p.add_argument("--max-num-features", type=int)
    p.add_argument("--matcher", default="auto", choices=["auto", "pairs", "sequential", "exhaustive"])
    p.add_argument("--overlap", type=int, default=10)
    p.add_argument("--pair-window", type=float, default=1.0, help="seconds, cross-device pairing")
    p.add_argument("--vocab-tree", help="vocabulary tree for sequential loop detection")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--force", action="store_true", help="delete the workspace first")
    p.set_defaults(fn=_cmd_sfm)

    p = sub.add_parser("render", help="render a point cloud + camera frustums to PNG")
    p.add_argument("--ply", required=True)
    p.add_argument("--frustums")
    p.add_argument("--out", required=True)
    p.add_argument("--size", default="1600x1000")
    p.add_argument("--azimuth", type=float, default=35.0)
    p.add_argument("--elevation", type=float, default=25.0)
    p.add_argument("--distance", type=float, default=1.6)
    p.add_argument("--point-size", type=int, default=2)
    p.add_argument("--model", help="only draw cameras of this sub-model id")
    p.add_argument("--color-by", default="rgb", choices=["rgb", "height"])
    p.add_argument("--frustum-scale", type=float, default=0.035, help="frustum size as a fraction of the scene extent")
    p.add_argument("--center-on", default="points", choices=["points", "cameras"])
    p.add_argument("--crop-percentile", type=float, default=1.0, help="drop points outside this percentile per axis")
    p.add_argument("--no-legend", action="store_true")
    p.set_defaults(fn=_cmd_render)

    p = sub.add_parser("prepare-splat", help="undistort a sub-model into images/ + sparse/0")
    p.add_argument("--images", required=True)
    p.add_argument("--model", required=True, help="path to a sparse sub-model, e.g. <workspace>/sparse/0")
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--max-image-size", type=int, default=1600)
    p.set_defaults(fn=_cmd_prepare_splat)

    p = sub.add_parser("train-splat", help="run the configured external 3DGS trainer")
    p.add_argument("--scene-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--command", help="template with {scene_dir} and {output_dir}; default $VOUCH_SPLAT_COMMAND")
    p.set_defaults(fn=_cmd_train_splat)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
