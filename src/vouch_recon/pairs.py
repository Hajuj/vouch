"""Choose which image pairs to match.

Exhaustive matching grows with N^2. With time-stamped captures, two cheaper
sources of candidate pairs cover most real overlap:

* sequential pairs inside each device (neighbouring frames of one walk), and
* cross-device pairs whose capture times lie within a window (different
  devices looking at the same moment).

The cross-device rule only works when device clocks agree. Captures with unknown
clock offsets need a different strategy (see ROADMAP.md).
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class ImageRecord:
    name: str  # path relative to the image root, POSIX separators, e.g. "cam0/0001.jpg"
    device: str
    timestamp: float | None = None  # seconds; any epoch, but shared across devices


def device_from_name(name: str) -> str:
    """Device = first folder of the relative path, else the file prefix before "_"."""
    path = PurePosixPath(name)
    if len(path.parts) > 1:
        return path.parts[0]
    return path.stem.split("_")[0]


def records_from_tree(image_root: Path, extensions=(".jpg", ".jpeg", ".png")) -> list[ImageRecord]:
    root = Path(image_root)
    records = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in extensions and path.is_file():
            name = path.relative_to(root).as_posix()
            records.append(ImageRecord(name=name, device=device_from_name(name)))
    return records


def load_manifest(path: Path) -> list[ImageRecord]:
    """Read ``[{"image": "cam0/x.jpg", "device": "cam0", "timestamp": 12.3}, ...]``."""
    entries = json.loads(Path(path).read_text())
    if isinstance(entries, dict):
        entries = entries["captures"]
    return [
        ImageRecord(
            name=e["image"],
            device=e.get("device") or device_from_name(e["image"]),
            timestamp=e.get("timestamp"),
        )
        for e in entries
    ]


def _ordered(records: list[ImageRecord]) -> list[ImageRecord]:
    return sorted(records, key=lambda r: (r.timestamp if r.timestamp is not None else float("inf"), r.name))


def sequential_pairs(records: list[ImageRecord], overlap: int) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    by_device: dict[str, list[ImageRecord]] = {}
    for record in records:
        by_device.setdefault(record.device, []).append(record)
    for items in by_device.values():
        ordered = _ordered(items)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 : i + 1 + overlap]:
                pairs.add(tuple(sorted((a.name, b.name))))
    return pairs


def time_window_pairs(records: list[ImageRecord], window_s: float) -> set[tuple[str, str]]:
    """Pairs of images from different devices captured within ``window_s`` seconds."""
    timed = sorted((r for r in records if r.timestamp is not None), key=lambda r: r.timestamp)
    stamps = [r.timestamp for r in timed]
    pairs: set[tuple[str, str]] = set()
    for i, a in enumerate(timed):
        hi = bisect.bisect_right(stamps, a.timestamp + window_s)
        for b in timed[i + 1 : hi]:
            if b.device != a.device:
                pairs.add(tuple(sorted((a.name, b.name))))
    return pairs


def write_pairs(pairs: set[tuple[str, str]], path: Path) -> int:
    lines = [f"{a} {b}" for a, b in sorted(pairs)]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)
