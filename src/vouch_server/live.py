"""WebSocket fan-out of new captures to scene subscribers.

In-process only: each API process knows its own subscribers. Running several API
processes would need a shared channel (e.g. Redis pub/sub) in front of this.
"""

from __future__ import annotations

from fastapi import WebSocket

GLOBAL = "global"
_subscribers: dict[str, set[WebSocket]] = {}


def subscribe(channel: str, ws: WebSocket) -> None:
    _subscribers.setdefault(channel, set()).add(ws)


def unsubscribe(channel: str, ws: WebSocket) -> None:
    _subscribers.get(channel, set()).discard(ws)


async def publish(channels: list[str], payload: dict) -> int:
    sent = 0
    for channel in channels:
        dead = set()
        for ws in list(_subscribers.get(channel, ())):
            try:
                await ws.send_json(payload)
                sent += 1
            except Exception:
                dead.add(ws)
        _subscribers.get(channel, set()).difference_update(dead)
    return sent
