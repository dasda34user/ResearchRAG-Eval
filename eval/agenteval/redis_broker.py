"""Production Redis Streams broker adapter using redis-py."""

from __future__ import annotations

import json
from typing import Any

from .broker import StreamMessage


class RedisStreamBroker:
    def __init__(self, redis_url: str, dlq_stream: str = "agenteval:dlq") -> None:
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self.dlq_stream = dlq_stream
        self._claim_cursor = {}

    def ensure_group(self, stream: str, group: str) -> None:
        try:
            self.client.xgroup_create(stream, group, id="0", mkstream=True)
        except Exception as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def xadd(self, stream: str, payload: dict[str, Any]) -> str:
        return self.client.xadd(stream, {"payload": json.dumps(payload, ensure_ascii=False)})

    def xreadgroup(self, stream: str, group: str, consumer: str, count: int = 1) -> list[StreamMessage]:
        resp = self.client.xreadgroup(group, consumer, {stream: ">"}, count=count, block=1000)
        out: list[StreamMessage] = []
        for _sname, messages in resp or []:
            for msg_id, fields in messages:
                out.append(
                    StreamMessage(
                        message_id=msg_id,
                        stream=stream,
                        payload=json.loads(fields["payload"]),
                        consumer=consumer,
                    )
                )
        return out

    def xack(self, stream: str, group: str, message_id: str) -> bool:
        return bool(self.client.xack(stream, group, message_id))

    def xautoclaim(
        self, stream: str, group: str, consumer: str, min_idle_seconds: float, count: int = 10
    ) -> list[StreamMessage]:
        min_idle_ms = int(min_idle_seconds * 1000)
        key = (stream, group, consumer)
        next_id, messages, _deleted = self.client.xautoclaim(
            stream, group, consumer, min_idle_time=min_idle_ms, start_id=self._claim_cursor.get(key, "0-0"), count=count
        )
        out: list[StreamMessage] = []
        self._claim_cursor[key] = next_id
        for msg_id, fields in messages or []:
            out.append(
                StreamMessage(
                    message_id=msg_id,
                    stream=stream,
                    payload=json.loads(fields["payload"]),
                    consumer=consumer,
                )
            )
        return out

    def send_to_dlq(self, stream: str, payload: dict[str, Any], reason: str) -> None:
        self.client.xadd(
            self.dlq_stream,
            {"source_stream": stream, "reason": reason, "payload": json.dumps(payload, ensure_ascii=False)},
        )
