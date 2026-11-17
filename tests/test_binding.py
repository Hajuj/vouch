import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from vouch_provenance import binding_hash, canonical_string, format_utc, verify_binding

VECTORS = json.loads((Path(__file__).parent / "binding_vectors.json").read_text())["vectors"]


def _when(v):
    return datetime.fromtimestamp(v["captured_at_unix_ms"] / 1000, tz=timezone.utc)


@pytest.mark.parametrize("v", VECTORS, ids=[v["name"] for v in VECTORS])
def test_golden_vectors(v):
    media = bytes.fromhex(v["media_hex"])
    assert canonical_string(v["lat"], v["lon"], _when(v), v["heading"]) == v["canonical"]
    assert binding_hash(media, v["lat"], v["lon"], _when(v), v["heading"]) == v["sha256"]


def test_verify_accepts_matching_and_normalises_case():
    v = VECTORS[0]
    media = bytes.fromhex(v["media_hex"])
    assert verify_binding(media, v["lat"], v["lon"], _when(v), v["heading"], v["sha256"].upper())


@pytest.mark.parametrize(
    "field,change",
    [
        ("media", lambda m: m[:-1] + bytes([m[-1] ^ 0x01])),
        ("lat", lambda x: x + 1e-6),
        ("lon", lambda x: x - 1e-6),
        ("captured_at", lambda t: t + timedelta(seconds=1)),
        ("heading", lambda h: h + 0.01),
    ],
)
def test_any_bound_field_change_breaks_the_hash(field, change):
    v = VECTORS[0]
    args = dict(
        media=bytes.fromhex(v["media_hex"]), lat=v["lat"], lon=v["lon"],
        captured_at=_when(v), heading=v["heading"],
    )
    args[field] = change(args[field])
    assert not verify_binding(claimed_hash=v["sha256"], **args)


def test_sub_second_changes_are_not_bound():
    v = VECTORS[0]
    media = bytes.fromhex(v["media_hex"])
    later = _when(v) + timedelta(milliseconds=900)
    assert verify_binding(media, v["lat"], v["lon"], later, v["heading"], v["sha256"])


def test_offsets_are_normalised_to_utc():
    plus_two = datetime(2026, 4, 25, 16, 30, 0, tzinfo=timezone(timedelta(hours=2)))
    assert format_utc(plus_two) == "2026-04-25T14:30:00Z"


def test_naive_datetimes_are_rejected():
    with pytest.raises(ValueError):
        format_utc(datetime(2026, 4, 25, 14, 30, 0))
