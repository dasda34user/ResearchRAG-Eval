"""Background OutboxRelay and EvalWorker runners for Docker Compose deployments."""

from __future__ import annotations

import os
import sys
import time

from .engine import EvalWorker, OutboxRelay
from .pg_store import PostgresStore
from .redis_broker import RedisStreamBroker
from .researchrag_runner import run_researchrag_case
from .runner import sample_agent_runner


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "worker"
    dsn = os.environ["DATABASE_URL"]
    redis_url = os.environ["REDIS_URL"]
    worker_id = os.getenv("WORKER_ID", f"worker-{os.getpid()}")
    runner_name = os.getenv("AGENT_RUNNER", "sample").lower()
    runner_fn = run_researchrag_case if runner_name == "researchrag" else sample_agent_runner

    store = PostgresStore(dsn)
    store.init_schema()
    broker = RedisStreamBroker(redis_url)

    if mode == "relay":
        relay = OutboxRelay(store, broker)
        print("[relay] started", flush=True)
        while True:
            n = relay.relay_once(batch_size=50)
            if n:
                print(f"[relay] published {n} outbox events", flush=True)
            time.sleep(0.3)
    else:
        worker = EvalWorker(
            worker_id=worker_id,
            store=store,
            broker=broker,
            runner=runner_fn,
            lease_seconds=max(150 if runner_name == "researchrag" else 1, int(os.getenv("LEASE_SECONDS", "30"))),
        )
        print(f"[worker] started ({worker_id})", flush=True)
        last_reclaim = 0.0
        while True:
            outcomes = worker.run_once(count=1)
            if outcomes:
                print(f"[worker] processed: {outcomes}", flush=True)
            now = time.monotonic()
            if now - last_reclaim >= 5.0:
                reclaimed = worker.reclaim_and_run(min_idle_seconds=worker.lease_seconds, count=1)
                if reclaimed:
                    print(f"[worker] reclaimed: {reclaimed}", flush=True)
                last_reclaim = now
            time.sleep(0.1)


if __name__ == "__main__":
    main()
