from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api import captures, scenes
from .config import get_settings

settings = get_settings()

app = FastAPI(
    title="Vouch API",
    version="0.1.0",
    description=(
        "Upload images whose bytes are bound to capture time, position and heading; query them "
        "by place and time; group them into scenes and reconstruct each scene with COLMAP."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(captures.router)
app.include_router(scenes.router)

if settings.STORAGE_BACKEND == "local":
    root = Path(settings.STORAGE_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    app.mount("/files", StaticFiles(directory=root), name="files")


@app.get("/health", tags=["infra"])
async def health() -> dict:
    return {"status": "ok"}
