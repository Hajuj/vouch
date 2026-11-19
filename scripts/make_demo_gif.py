"""Build the README animation: the demo reconstruction, then each input frame next to its estimated pose.

It opens on the finished reconstruction from `make demo` (sparse points coloured by height,
one frustum per registered image, coloured by device) and orbits it. Then it replays the
input frames in capture order: on the left, the frames the cameras took at the same moment
(TUM VI room4, CC BY 4.0); on the right, the pose SfM estimated for each, with the path so
far. This replays the finished offline reconstruction in capture order; it is not an
incremental or real-time reconstruction.

Run it after scripts/run_demo.sh, which leaves the frames in data/demo/images and the
model in outputs/demo. GIF encoding needs ffmpeg. The README's copy was made with

    python scripts/make_demo_gif.py --out docs/img/demo_two_cameras.gif
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vouch_recon.render import (
    crop_points,
    device_colors,
    draw_points,
    frustum_lines,
    height_colors,
    load_cameras,
    orbit_view,
    read_ply,
    scene_up,
)

BACKGROUND = (11, 11, 15)
TEXT = (230, 230, 230)
MUTED = (150, 150, 160)
GAP = 12  # px around each input-frame thumbnail
GREY_LEVELS = 32


def mix(color, amount: float, base=BACKGROUND) -> tuple[int, int, int]:
    """`amount` of `color` over `base`: 1 keeps the colour, 0 gives the base."""
    return tuple(int(round(b + (c - b) * amount)) for c, b in zip(color, base))


def thumbnail(path: Path, side: int, registered: bool) -> Image.Image:
    """Downscaled, brightened copy of an input frame, dimmed if SfM did not register it."""
    if not path.exists():
        return Image.new("RGB", (side, side), BACKGROUND)
    img = Image.open(path).convert("L").resize((side, side), Image.Resampling.LANCZOS)
    v = np.asarray(img, dtype=np.float64) / 255.0
    v = np.clip(1.15 * v**0.75, 0, 1)  # the room is dimly lit; a fixed curve, so frames do not flicker
    if not registered:
        v *= 0.35
    v = np.round(v * (GREY_LEVELS - 1)) / (GREY_LEVELS - 1)  # fewer grey levels keep the GIF small
    return Image.fromarray((v * 255).astype(np.uint8)).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--images", default="data/demo/images", help="one folder per device, frames named <time_ns>.jpg")
    ap.add_argument("--ply", default="outputs/demo/sparse.ply")
    ap.add_argument("--frustums", default="outputs/demo/frustums.json")
    ap.add_argument("--out", default="outputs/demo/demo_two_cameras.gif")
    ap.add_argument("--size", default="800x400", help="WxH of the animation")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--azimuth", type=float, default=30.0)
    ap.add_argument("--elevation", type=float, default=50.0)
    ap.add_argument("--distance", type=float, default=0.8, help="view distance as a multiple of the scene extent")
    ap.add_argument("--point-size", type=int, default=2)
    ap.add_argument("--frustum-scale", type=float, default=0.02, help="frustum depth as a fraction of the scene extent")
    ap.add_argument("--hold", type=int, default=12, help="frames showing the finished model before the orbit")
    ap.add_argument("--orbit-frames", type=int, default=40)
    ap.add_argument("--dip", type=float, default=20.0, help="degrees the orbit dips below --elevation halfway round")
    ap.add_argument("--colors", type=int, default=112, help="GIF palette size")
    args = ap.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        sys.exit("ffmpeg not found on PATH (e.g. brew install ffmpeg / apt install ffmpeg)")
    width, height = (int(v) for v in args.size.lower().split("x"))
    image_root = Path(args.images)
    devices = sorted(p.name for p in image_root.iterdir() if p.is_dir()) if image_root.is_dir() else []
    stamps = sorted({p.stem for d in devices for p in (image_root / d).glob("*.jpg")}, key=int)
    if not stamps:
        sys.exit(f"no frames under {image_root}/<device>/ (run scripts/run_demo.sh first)")

    points, colors = read_ply(Path(args.ply))
    cameras = load_cameras(Path(args.frustums))
    by_name = {cam["name"]: cam for cam in cameras}
    color_of = device_colors(cameras)
    n_models = len({cam["model"] for cam in cameras})
    n_frames = sum((image_root / d / f"{s}.jpg").exists() for s in stamps for d in devices)
    n_registered = sum(f"{d}/{s}.jpg" in by_name for s in stamps for d in devices)
    where = "one model" if n_models == 1 else f"{n_models} models"
    summary = f"{n_registered} of {n_frames} images registered in {where}, {len(points):,} points"

    side = (height - (len(devices) + 1) * GAP) // len(devices)
    left = side + 2 * GAP
    pts, _, extent = crop_points(points, colors, 1.0)
    up = scene_up(cameras)
    cols = (height_colors(pts, up) * 0.85).astype(np.uint8)  # slightly dimmed so frustums stand out
    center = np.median([cam["position"] for cam in cameras], axis=0)  # keep the camera path in the middle
    small, large = args.frustum_scale * extent, 2.5 * args.frustum_scale * extent
    font = ImageFont.load_default(size=13)

    def view_at(azimuth: float, elevation: float):
        return orbit_view(center, up, extent, width - left, height, azimuth, elevation, args.distance)

    def draw_frustums(img: Image.Image, view, cams, color, size: float, line_width: int) -> None:
        draw = ImageDraw.Draw(img)
        for cam in cams:
            for line in frustum_lines(view, cam, size) or []:
                draw.line(line, fill=color(cam), width=line_width)

    def text(draw: ImageDraw.ImageDraw, xy, s: str, fill=TEXT) -> None:
        draw.text(xy, s, font=font, fill=fill, stroke_width=2, stroke_fill=BACKGROUND)

    def centre_px(view, cam) -> tuple[float, float] | None:
        uv, z = view.project(cam["position"][None, :])
        return (float(uv[0, 0]), float(uv[0, 1])) if z[0] > 1e-6 else None

    def panel_for(stamp: str) -> tuple[Image.Image, list[dict], int]:
        """Every device's frame at `stamp`, the registered cameras among them, and how many frames exist."""
        panel = Image.new("RGB", (left, height), BACKGROUND)
        draw = ImageDraw.Draw(panel)
        current, present = [], 0
        for i, device in enumerate(devices):
            path = image_root / device / f"{stamp}.jpg"
            cam = by_name.get(f"{device}/{stamp}.jpg")
            present += path.exists()
            if cam is not None:
                current.append(cam)
            y = GAP + i * (side + GAP)
            panel.paste(thumbnail(path, side, cam is not None), (GAP, y))
            draw.rectangle([GAP + 8, y + 10, GAP + 18, y + 20], fill=color_of.get(device, MUTED))
            text(draw, (GAP + 24, y + 7), device)
            if cam is None and path.exists():
                text(draw, (GAP + 8, y + side - 24), "not registered")
        return panel, current, present

    def finished(view) -> Image.Image:
        scene = draw_points(view, pts, cols, args.point_size)
        draw_frustums(scene, view, cameras, lambda c: color_of[c["device"]], small, 1)
        return scene

    tmp = Path(tempfile.mkdtemp(prefix="vouch-gif-"))
    count = 0

    def emit(panel: Image.Image, scene: Image.Image, top: str, bottom: str) -> None:
        nonlocal count
        frame = Image.new("RGB", (width, height), BACKGROUND)
        frame.paste(panel, (0, 0))
        frame.paste(scene, (left, 0))
        draw = ImageDraw.Draw(frame)
        text(draw, (left + 10, 8), top, MUTED)
        text(draw, (left + 10, height - 24), bottom)
        frame.save(tmp / f"f{count:04d}.png")
        count += 1

    try:
        start = view_at(args.azimuth, args.elevation)

        # 1. The finished model, then an orbit. The GIF opens on this, so its first frame also works as a still.
        first_panel = panel_for(stamps[0])[0]
        still = finished(start)
        for _ in range(args.hold):
            emit(first_panel, still, "finished model", summary)
        for k in range(1, args.orbit_frames):
            s = k / args.orbit_frames
            view = view_at(args.azimuth + 360 * s, args.elevation - args.dip * math.sin(math.pi * s))
            emit(first_panel, finished(view), "finished model", summary)

        # 2. The input frames in capture order, each with the pose estimated for it.
        trail = draw_points(start, pts, cols, args.point_size)  # gathers the path of the poses already shown
        trail_draw = ImageDraw.Draw(trail)
        last: dict[str, tuple[float, float]] = {}
        seen = registered = 0
        for stamp in stamps:
            panel, current, present = panel_for(stamp)
            seen += present
            registered += len(current)
            scene = trail.copy()
            draw_frustums(scene, start, current, lambda c: color_of[c["device"]], large, 2)
            emit(panel, scene, f"capture time {(int(stamp) - int(stamps[0])) / 1e9:.0f} s",
                 f"{registered} of {seen} images registered")
            for cam in current:  # leave a dot where each pose was, joined per device into a path
                p = centre_px(start, cam)
                if p is None:
                    continue
                color = color_of[cam["device"]]
                if cam["device"] in last:
                    trail_draw.line([last[cam["device"]], p], fill=mix(color, 0.35), width=1)
                trail_draw.ellipse([p[0] - 1.5, p[1] - 1.5, p[0] + 1.5, p[1] + 1.5], fill=mix(color, 0.8))
                last[cam["device"]] = p

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        palette = (f"[0:v]split[a][b];[a]palettegen=max_colors={args.colors}:stats_mode=full[p];"
                   "[b][p]paletteuse=dither=none:diff_mode=rectangle")
        subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", str(args.fps), "-i", str(tmp / "f%04d.png"),
                        "-filter_complex", palette, "-loop", "0", str(out)], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"{out}: {count} frames, {count / args.fps:.1f} s at {args.fps} fps, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
