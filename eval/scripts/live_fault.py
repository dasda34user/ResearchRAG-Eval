"""Crash a real child after durable writes. Dedicated test DB only."""

import os
import sys
import time
import uuid
from agenteval import CreateRunRequest, EvalCase, ExpectedTrace, EvalWorker, OutboxRelay
from agenteval.pg_store import PostgresStore
from agenteval.redis_broker import RedisStreamBroker
from agenteval.researchrag_runner import run_researchrag_case
import subprocess
from agenteval.engine import FaultConfig


def worker(store, broker, stream, identity, **kw):
    return EvalWorker(
        worker_id=identity,
        store=store,
        broker=broker,
        stream_name=stream,
        runner=run_researchrag_case,
        **kw
    )


def drill():
    stream = "drill:" + uuid.uuid4().hex
    store = PostgresStore(os.environ["PG_DSN"], stream)
    broker = RedisStreamBroker(os.environ["REDIS_URL"])
    store.init_schema()
    cases = [
        EvalCase(
            case_id=str(i),
            question="OpenBMI 的采样率是多少？",
            expected=ExpectedTrace(expected_pages=[3]),
        )
        for i in range(2)
    ]
    rid = store.create_run(CreateRunRequest(name=stream, cases=cases))["run_id"]
    OutboxRelay(store, broker).relay_once()
    child = subprocess.run([sys.executable, __file__, stream], timeout=140)
    assert child.returncode == 77, child.returncode
    items = store.get_replay(rid)["items"]
    first = next(i for i in items if i["status"] == "claimed")
    assert len(first["steps"]) == 2
    second = next(i for i in items if i["status"] == "pending")
    w = worker(
        store,
        broker,
        stream,
        "standby",
        fault=FaultConfig(drop_ack_item_ids_once={second["item_id"]}),
    )
    assert w.reclaim_and_run() == ["leased"]
    assert broker.client.xpending(stream, w.group_name)["pending"] == 1
    with store._connect() as conn:
        conn.execute(
            "UPDATE eval_items SET lease_until=NOW()-interval '1 second' WHERE item_id=%s",
            (first["item_id"],),
        )
    start = time.monotonic()
    assert w.reclaim_and_run() == ["completed"]
    recovery = time.monotonic() - start
    assert w.run_once(count=1) == ["ack_dropped"]
    assert w.reclaim_and_run() == ["skipped"]
    assert not store.complete_item_cas(
        item_id=first["item_id"],
        expected_version=first["version"],
        result_payload={},
        passed=False,
    )
    replay = store.get_replay(rid)
    assert all(
        len(i["steps"]) == 4 and i["status"] == "completed" for i in replay["items"]
    )
    assert not broker.client.xpending(stream, w.group_name)["pending"]
    print(rid, round(recovery, 2), w.stats, replay["run"]["summary"])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        drill()
    else:
        stream = sys.argv[1]
        store = PostgresStore(os.environ["PG_DSN"], stream)
        orig = store.record_step_idempotent

        def persist(**kw):
            result = orig(**kw)
            if kw["step_index"] == 1:
                os._exit(77)
            return result

        store.record_step_idempotent = persist
        worker(
            store,
            RedisStreamBroker(os.environ["REDIS_URL"]),
            stream,
            "victim",
            lease_seconds=150,
        ).run_once(count=1)
