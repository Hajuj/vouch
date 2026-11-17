"""Object storage for captures and reconstruction outputs: a local directory or any S3-compatible store."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .config import Settings, get_settings


class Storage(Protocol):
    def put(self, key: str, data: bytes, content_type: str) -> None: ...
    def get(self, key: str) -> bytes: ...
    def url(self, key: str) -> str: ...


class LocalStorage:
    """Files under ``root``; the API serves them at ``/files/<key>``."""

    def __init__(self, root: str, public_base_url: str):
        self.root = Path(root).resolve()
        self.base = public_base_url.rstrip("/")

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root not in path.parents:
            raise ValueError(f"invalid storage key: {key}")
        return path

    def put(self, key: str, data: bytes, content_type: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def url(self, key: str) -> str:
        return f"{self.base}/files/{key}"


class S3Storage:
    def __init__(self, bucket: str, endpoint_url: str = "", region: str = ""):
        import boto3

        self.bucket = bucket
        self.client = boto3.client("s3", endpoint_url=endpoint_url or None, region_name=region or None)

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def get(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def url(self, key: str) -> str:
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=3600)


def get_storage() -> Storage:
    """FastAPI dependency (no parameters, so nothing is mistaken for request input)."""
    return build_storage(get_settings())


def build_storage(settings: Settings) -> Storage:
    if settings.STORAGE_BACKEND == "s3":
        if not settings.S3_BUCKET:
            raise RuntimeError("STORAGE_BACKEND=s3 needs S3_BUCKET")
        return S3Storage(settings.S3_BUCKET, settings.S3_ENDPOINT_URL, settings.S3_REGION)
    return LocalStorage(settings.STORAGE_ROOT, settings.PUBLIC_BASE_URL)
