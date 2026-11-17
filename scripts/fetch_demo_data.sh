#!/usr/bin/env bash
# Download the public demo sequence: TUM VI "room4", 512x512, EuRoC layout (about 1.36 GB).
#
# Dataset:  The TUM VI Benchmark for Evaluating Visual-Inertial Odometry (Schubert et al., IROS 2018)
# Source:   https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset
# Licence:  CC BY 4.0 (stated on the source page)
#
# Two hardware-synchronised fisheye cameras on one handheld rig, motion-capture
# ground truth for the whole sequence. Nothing is redistributed by this repo; the
# script downloads into data/ (git-ignored) and checks the published MD5.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/data/tumvi}"
NAME="dataset-room4_512_16"
URL="https://cdn2.vision.in.tum.de/tumvi/exported/euroc/512_16/${NAME}.tar"

mkdir -p "$DEST"
cd "$DEST"
if [ -d "$NAME/mav0/cam0/data" ]; then
  echo "already extracted: $DEST/$NAME"
  exit 0
fi
if [ ! -f "$NAME.tar" ]; then
  echo "downloading $NAME.tar (about 1.36 GB)"
  curl -fL --retry 3 -o "$NAME.tar.part" "$URL"
  mv "$NAME.tar.part" "$NAME.tar"
fi
curl -fsSL -o "$NAME.tar.md5" "$URL.md5"
expected="$(awk '{print $1}' "$NAME.tar.md5")"
if command -v md5sum >/dev/null 2>&1; then actual="$(md5sum "$NAME.tar" | awk '{print $1}')"; else actual="$(md5 -q "$NAME.tar")"; fi
if [ "$expected" != "$actual" ]; then
  echo "MD5 mismatch: expected $expected got $actual" >&2
  exit 1
fi
echo "MD5 ok ($actual)"
tar -xf "$NAME.tar" "$NAME/mav0/cam0" "$NAME/mav0/cam1" "$NAME/mav0/mocap0" "$NAME/mav0/imu0" "$NAME/dso/camchain.yaml"
echo "extracted to $DEST/$NAME"
