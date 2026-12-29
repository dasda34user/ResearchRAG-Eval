"""In-memory Redis Streams equivalent for local runs and deterministic chaos tests."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StreamMessage:
    message_id: str
    stream: str
    payload: dict[str, Any]
    delivered_at: float = 0.0
    consumer: str | None = None
    deliveries: int = 0


@dataclass
class _GroupState:
    cursor: int = 0
    pending: dict[str, StreamMessage] = field(default_factory=dict)


class InMemoryStreamBroker:
    """Faithfully models Redis Streams XADD / XREADGROUP / XACK / XAUTOCLAIM / DLQ."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._streams: dict[str, list[StreamMessage]] = {}
        self._seq: dict[str, int] = {}
        self._groups: dict[tuple[str, str], _GroupState] = {}
        self.dlq: list[dict[str, Any]] = []

    def ensure_group(self, stream: str, group: str) -> None:
        with self._lock:
            self._streams.setdefault(stream, [])
            self._groups.setdefault((stream, group), _GroupState())

    def xadd(self, stream: str, payload: dict[str, Any]) -> str:
        with self._lock:
            seq = self._seq.get(stream, 0) + 1
            self._seq[stream] = seq
            msg_id = f"{int(time.time() * 1000)}-{seq}"
            msg = StreamMessage(message_id=msg_id, stream=stream, payload=dict(payload))
            self._streams.setdefault(stream, []).append(msg)
            return msg_id

    def xreadgroup(self, stream: str, group: str, consumer: str, count: int = 1) -> list[StreamMessage]:
        with self._lock:
            self.ensure_group(stream, group)
            entries = self._streams[stream]
            state = self._groups[(stream, group)]
            out: list[StreamMessage] = []
            now = time.monotonic()
            while state.cursor < len(entries) and len(out) < count:
                msg = entries[state.cursor]
                state.cursor += 1
                msg.consumer = consumer
                msg.delivered_at = now
                msg.deliveries += 1
                state.pending[msg.message_id] = msg
                out.append(msg)
            return out

    def xack(self, stream: str, group: str, message_id: str) -> bool:
        with self._lock:
            state = self._groups.get((stream, group))
            if state is None:
                return False
            return state.pending.pop(message_id, None) is not None

    def xautoclaim(
        self, stream: str, group: str, consumer: str, min_idle_seconds: float, count: int = 10
    ) -> list[StreamMessage]:
        with self._lock:
            state = self._groups.get((stream, group))
            if state is None:
                return []
            now = time.monotonic()
            reclaimed: list[StreamMessage] = []
            for msg in list(state.pending.values()):
                if len(reclaimed) >= count:
                    break
                if (now - msg.delivered_at) >= min_idle_seconds:
                    msg.consumer = consumer
                    msg.delivered_at = now
                    msg.deliveries += 1
                    reclaimed.append(msg)
            return reclaimed

    def send_to_dlq(self, stream: str, payload: dict[str, Any], reason: str) -> None:
        with self._lock:
            self.dlq.append({"stream": stream, "payload": dict(payload), "reason": reason})

    def pending_count(self, stream: str, group: str) -> int:
        with self._lock:
            state = self._groups.get((stream, group))
            return len(state.pending) if state else 0
