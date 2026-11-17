"""Server checks that need no database. The full stack is exercised by scripts/stack_demo.py."""

import io
import json
import os
import tempfile
from datetime import datetime, timezone

import pytest

os.environ.setdefault("STORAGE_ROOT", tempfile.mkdtemp(prefix="vouch-test-storage-"))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from vouch_provenance import binding_hash  # noqa: E402
from vouch_server.db import get_session  # noqa: E402
from vouch_server.main import app  # noqa: E402
from vouch_server.schemas import CaptureMetadata, ReconOptions, SceneCreate  # noqa: E402
from vouch_server.storage import LocalStorage, get_storage  # noqa: E402
from vouch_server.thumbnail import make_thumbnail  # noqa: E402

WHEN = datetime(2026, 4, 25, 14, 30, tzinfo=timezone.utc)


def _jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 30, 200)).save(buf, format="JPEG")
    return buf.getvalue()


class _NoDatabase:
    async def scalar(self, *a, **k):
        raise AssertionError("the request should have been rejected before touching the database")


async def _no_db():
    yield _NoDatabase()


@pytest.fixture
def client(tmp_path):
    app.dependency_overrides[get_session] = _no_db
    app.dependency_overrides[get_storage] = lambda: LocalStorage(str(tmp_path), "http://test")
    yield TestClient(app)
    app.dependency_overrides.clear()


def _meta(media: bytes, **change) -> dict:
    meta = {"lat": 37.774929, "lon": -122.419416, "captured_at": "2026-04-25T14:30:00Z", "heading": 90.0,
            "pitch": 1.0, "roll": 0.0, "yaw": 90.0, "altitude": 15.0}
    meta["hash"] = binding_hash(media, meta["lat"], meta["lon"], WHEN, meta["heading"])
    meta.update(change)
    return meta


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_rejects_hash_mismatch_before_storage(client, tmp_path):
    media = _jpeg()
    meta = _meta(media, lat=37.774930)  # metadata changed after hashing
    r = client.post("/captures", data={"metadata": json.dumps(meta), "device_id": "phone-a"},
                    files={"file": ("a.jpg", media, "image/jpeg")})
    assert r.status_code == 400 and "binding hash" in r.json()["detail"]
    assert not any(tmp_path.rglob("*.jpg"))


def test_upload_rejects_flipped_byte(client):
    media = _jpeg()
    meta = _meta(media)
    tampered = bytearray(media)
    tampered[len(tampered) // 2] ^= 1
    r = client.post("/captures", data={"metadata": json.dumps(meta), "device_id": "phone-a"},
                    files={"file": ("a.jpg", bytes(tampered), "image/jpeg")})
    assert r.status_code == 400


@pytest.mark.parametrize("content_type,status", [("video/mp4", 415), ("text/plain", 415)])
def test_upload_rejects_unsupported_media(client, content_type, status):
    media = b"not an image"
    r = client.post("/captures", data={"metadata": json.dumps(_meta(media)), "device_id": "d"},
                    files={"file": ("a.bin", media, content_type)})
    assert r.status_code == status


def test_upload_rejects_bad_metadata_and_device_id(client):
    media = _jpeg()
    bad_time = _meta(media, captured_at="2026-04-25T14:30:00")  # no timezone
    r = client.post("/captures", data={"metadata": json.dumps(bad_time), "device_id": "d"},
                    files={"file": ("a.jpg", media, "image/jpeg")})
    assert r.status_code == 422
    r = client.post("/captures", data={"metadata": json.dumps(_meta(media)), "device_id": "../etc"},
                    files={"file": ("a.jpg", media, "image/jpeg")})
    assert r.status_code == 422


def test_schemas():
    with pytest.raises(ValidationError):
        CaptureMetadata(lat=0, lon=0, captured_at=datetime(2026, 1, 1), heading=0, hash="0" * 64)
    with pytest.raises(ValidationError):
        CaptureMetadata(lat=91, lon=0, captured_at=WHEN, heading=0, hash="0" * 64)
    with pytest.raises(ValidationError):
        SceneCreate(lat=0, lon=0, radius_m=10, since=WHEN, until=WHEN)
    with pytest.raises(ValidationError):
        ReconOptions(camera_model="FOV")
    assert ReconOptions(camera_model="OPENCV_FISHEYE", focal_length_factor=0.37).model_dump(exclude_none=True) == {
        "camera_model": "OPENCV_FISHEYE", "focal_length_factor": 0.37}


def test_local_storage_roundtrip_and_traversal(tmp_path):
    store = LocalStorage(str(tmp_path), "http://api")
    store.put("captures/2026/04/25/x.jpg", b"abc", "image/jpeg")
    assert store.get("captures/2026/04/25/x.jpg") == b"abc"
    assert store.url("captures/2026/04/25/x.jpg") == "http://api/files/captures/2026/04/25/x.jpg"
    with pytest.raises(ValueError):
        store.put("../outside.txt", b"x", "text/plain")


def test_thumbnail_is_400px_jpeg():
    thumb = Image.open(io.BytesIO(make_thumbnail(_jpeg())))
    assert thumb.size == (400, 400) and thumb.format == "JPEG"


def test_openapi_lists_the_public_routes():
    paths = set(app.openapi()["paths"])
    assert {"/captures", "/captures/nearby", "/captures/{capture_id}", "/scenes", "/scenes/{scene_id}",
            "/scenes/{scene_id}/reconstruct", "/scenes/{scene_id}/timeline", "/scenes/{scene_id}/captures",
            "/health"} <= paths


def test_dependencies_add_no_hidden_request_fields():
    """Regression: a dependency with a pydantic-model parameter becomes an extra body field."""
    schema = app.openapi()
    body = schema["paths"]["/scenes"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert body.get("$ref", "").endswith("/SceneCreate")
