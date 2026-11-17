# Capture binding (v1)

A capture is bound when the device computes a hash over the media bytes and the
capture metadata at the moment of capture, and the server recomputes that hash
from what it receives.

## Canonical form

```
canonical = "{lat:.6f}:{lon:.6f}:{utc}:{heading:.2f}"
utc       = capture time in UTC, formatted yyyy-MM-dd'T'HH:mm:ss'Z' (whole seconds, truncated)
payload   = media_bytes + ":" + canonical          (UTF-8)
hash      = lowercase hex SHA-256(payload)
```

Example:

```
canonical = 37.774929:-122.419416:2026-04-25T14:30:00Z:90.00
```

Reference implementations:
- Python: `src/vouch_provenance/binding.py`
- Swift (CryptoKit): `clients/swift/CaptureBinding.swift`

Both must reproduce `tests/binding_vectors.json`. To check the Swift side:

```bash
cd clients/swift && swiftc CaptureBinding.swift main.swift -o vector-check && ./vector-check ../../tests/binding_vectors.json
```

The vectors include edge cases that cross-language implementations get wrong easily:
- a rounding tie: heading `0.125` formats as `0.12` in both languages;
- a value that rounds up: `359.996` becomes `360.00`;
- sub-second truncation: `…:59.999Z` becomes `…:59Z`.

## What is bound and what is not

| Field | Bound | Notes |
|---|---|---|
| Media bytes | yes | The whole file. Re-encoding, cropping or stripping metadata breaks the hash. |
| Latitude, longitude | yes | 6 decimals (about 0.1 m). |
| Capture time | yes | To the second. Sub-second differences do not change the hash. |
| Compass heading | yes | 2 decimals. |
| Altitude, pitch, roll, yaw | no | Uploaded and stored, but can change without breaking the hash. |
| Per-frame pose samples (video) | no | The original capture app recorded them at 5 Hz; this API accepts images only. |
| Device identity | no | `device_id` is client-supplied and unauthenticated. |

## Server behaviour

`POST /captures` takes `file`, `metadata` (JSON) and `device_id`:
1. It validates the metadata. A timezone is required, and lat/lon/heading are range-checked.
2. It recomputes the hash from the received bytes and the four bound fields.
3. It returns 400 if the hash does not match, and 409 if a capture with that hash already exists.
4. It stores the media and a thumbnail, then writes the row with a PostGIS point.

The comparison is constant-time. Timezone-naive timestamps are rejected rather than read as server-local time, which would make the hash depend on the server's timezone.

## What a matching hash does and does not show

A match shows that the bytes and the four bound fields are the same as when the hash was computed.

It does not show:
- **Who computed it.** There is no device key or signature, so anyone who has the bytes and metadata can compute a matching hash.
- **Whether the values were true when recorded.** Sensor readings and the device clock can be wrong or spoofed before hashing.
- **Whether the scene in the image is real.**

Closing these gaps would need hardware-backed signing and independent corroboration, neither of which is implemented here.
