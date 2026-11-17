from __future__ import annotations

from collections.abc import AsyncIterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, sessionmaker

from .config import get_settings


@lru_cache
def async_engine() -> AsyncEngine:
    return create_async_engine(get_settings().database_url(), pool_pre_ping=True)


@lru_cache
def sync_engine() -> Engine:
    return create_engine(get_settings().database_url(), pool_pre_ping=True)


async def get_session() -> AsyncIterator[AsyncSession]:
    async with async_sessionmaker(async_engine(), expire_on_commit=False)() as session:
        yield session


def sync_session() -> Session:
    return sessionmaker(sync_engine(), expire_on_commit=False)()
