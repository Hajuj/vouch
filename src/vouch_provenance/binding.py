"""Capture binding: SHA-256 over the media bytes plus the capture metadata.

This is the v1 contract the capture client and the server share:

    canonical = f"{lat:.6f}:{lon:.6f}:{utc}:{heading:.2f}"
    utc       = capture time in UTC, "%Y-%m-%dT%H:%M:%SZ" (whole seconds, truncated)
    payload   = media_bytes + b":" + canonical.encode("utf-8")
    hash      = sha256(payload).hexdigest()

The client computes the hash at the shutter; the server recomputes it from the
uploaded bytes and the submitted metadata and rejects the upload on mismatch.

What is bound: the exact media bytes (the whole file, for video too), latitude
and longitude (6 decimals), capture time to the second, compass heading
(2 decimals).

What is not bound: altitude, pitch/roll/yaw, sub-second time, per-frame pose
samples, device identity. These are stored next to the capture but can be
changed without breaking the hash.

There is no signature. Anyone holding the bytes and the metadata can recompute
a matching hash, so the hash shows the bytes and these four fields are unchanged
since the hash was computed, not who computed it or whether the values are true.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import datetime, timezone

BINDING_VERSION = 1
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def format_utc(captured_at: datetime) -> str:
    """Format a timezone-aware datetime the way the capture client does.

    Naive datetimes are rejected: interpreting them as local time would make the
    hash depend on the server's timezone.
    """
    if captured_at.tzinfo is None or captured_at.utcoffset() is None:
        raise ValueError("captured_at must be timezone-aware")
    return captured_at.astimezone(timezone.utc).strftime(UTC_FORMAT)


def canonical_string(lat: float, lon: float, captured_at: datetime, heading: float) -> str:
    return f"{lat:.6f}:{lon:.6f}:{format_utc(captured_at)}:{heading:.2f}"


def binding_hash(
    media: bytes, lat: float, lon: float, captured_at: datetime, heading: float
) -> str:
    payload = media + b":" + canonical_string(lat, lon, captured_at, heading).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_binding(
    media: bytes,
    lat: float,
    lon: float,
    captured_at: datetime,
    heading: float,
    claimed_hash: str,
) -> bool:
    expected = binding_hash(media, lat, lon, captured_at, heading)
    return hmac.compare_digest(expected, claimed_hash.strip().lower())


@dataclass(frozen=True)
class BoundFields:
    """The metadata fields covered by the v1 binding."""

    lat: float
    lon: float
    captured_at: datetime
    heading: float

    def canonical(self) -> str:
        return canonical_string(self.lat, self.lon, self.captured_at, self.heading)

    def hash(self, media: bytes) -> str:
        return binding_hash(media, self.lat, self.lon, self.captured_at, self.heading)
