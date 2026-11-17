from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "vouch"
    POSTGRES_USER: str = "vouch"
    POSTGRES_PASSWORD: str = ""

    REDIS_URL: str = "redis://localhost:6379/0"

    STORAGE_BACKEND: Literal["local", "s3"] = "local"
    STORAGE_ROOT: str = "./data/storage"
    S3_BUCKET: str = ""
    S3_ENDPOINT_URL: str = ""
    S3_REGION: str = ""

    PUBLIC_BASE_URL: str = "http://localhost:8000"
    CORS_ORIGINS: str = "*"
    MAX_UPLOAD_BYTES: int = 25 * 1024 * 1024

    COLMAP_BIN: str = "colmap"
    RECON_WORKDIR: str = "./data/work"
    RECON_KEEP_WORKDIR: bool = False
    RECON_CAMERA_MODEL: str = "SIMPLE_RADIAL"
    RECON_FOCAL_LENGTH_FACTOR: float = 1.2
    RECON_MAX_IMAGE_SIZE: int = 1600
    RECON_SEQUENTIAL_OVERLAP: int = 10
    RECON_PAIR_WINDOW_SECONDS: float = 1.0

    def database_url(self) -> URL:
        # psycopg 3 serves both the async API engine and the sync worker/migrations engine.
        return URL.create(
            "postgresql+psycopg",
            username=self.POSTGRES_USER,
            password=self.POSTGRES_PASSWORD or None,
            host=self.POSTGRES_HOST,
            port=self.POSTGRES_PORT,
            database=self.POSTGRES_DB,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
