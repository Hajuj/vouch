#!/usr/bin/env bash
# Local end-to-end demo (no Docker): public two-camera sequence -> SfM -> ground-truth check -> still + viewer.
# Needs: Python 3.11+ with `pip install -e ".[recon]"`, COLMAP and curl on PATH.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python3}"

command -v colmap >/dev/null || { echo "COLMAP not found on PATH (e.g. brew install colmap / apt install colmap)" >&2; exit 1; }

bash scripts/fetch_demo_data.sh "$ROOT/data/tumvi"
"$PY" scripts/prepare_demo_frames.py --sequence data/tumvi/dataset-room4_512_16 --out data/demo

# Fisheye lenses (~195 deg): OPENCV_FISHEYE model, a focal-length prior of 0.37 x image width,
# one set of intrinsics per device folder, matching pairs from capture times.
"$PY" -m vouch_recon.cli sfm --images data/demo/images --manifest data/demo/captures.json \
  --out outputs/demo --camera-model OPENCV_FISHEYE --focal-length-factor 0.37 --max-image-size 512

"$PY" scripts/eval_tumvi.py --workspace outputs/demo --truth data/demo/ground_truth.json \
  --camchain data/tumvi/dataset-room4_512_16/dso/camchain.yaml

"$PY" -m vouch_recon.cli render --ply outputs/demo/sparse.ply --frustums outputs/demo/frustums.json \
  --out outputs/demo/render.png --color-by height --azimuth 30 --elevation 60 --distance 1.05 \
  --point-size 3 --frustum-scale 0.015

cat <<EOF

Done. Outputs in outputs/demo/ (summary.json, eval.json, sparse.ply, frustums.json, render.png).
Interactive viewer:
  $PY -m http.server 8080
  open "http://localhost:8080/viewer/?ply=/outputs/demo/sparse.ply&frustums=/outputs/demo/frustums.json"
EOF
