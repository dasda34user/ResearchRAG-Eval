"""One-command fault-injection verification report for AgentEval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agenteval import CreateRunRequest, EvalWorker, FaultConfig, InMemoryStreamBroker, OutboxRelay, SqliteStore
from agenteval.runner import build_sample_cases, sample_agent_runner


def main() -> None:
    report = {}

    # 1. Duplicate delivery (3x)
    store, broker = SqliteStore(":memory:"), InMemoryStreamBroker()
    relay = OutboxRelay(store, broker, fault=FaultConfig(duplicate_publish_count=2))
    worker = EvalWorker(worker_id="w1", store=store, broker=broker, runner=sample_agent_runner)
    run = store.create_run(CreateRunRequest(name="dup-3x", cases=build_sample_cases()))
    relay.relay_once()
    worker.run_once(count=30)
    report["duplicate_delivery_3x"] = {
        "run_status": store.get_run(run["run_id"])["status"],
        "completed": worker.stats["processed"],
        "dedup_skipped": worker.stats["dedup_skipped"],
        "step_rows": store.count_step_executions(run["run_id"]),
        "expected_step_rows": 24,
        "pending_after": broker.pending_count("agenteval:jobs", "agenteval-workers"),
    }

    # 2. Worker crash + lease recovery
    store, broker = SqliteStore(":memory:"), InMemoryStreamBroker()
    relay = OutboxRelay(store, broker)
    run = store.create_run(CreateRunRequest(name="crash-recover", cases=build_sample_cases()[:2]))
    target = store.list_items(run["run_id"])[0]["item_id"]
    w1 = EvalWorker(worker_id="w1", store=store, broker=broker, runner=sample_agent_runner, fault=FaultConfig(crash_item_ids_once={target}, crash_after_step_index=1))
    relay.relay_once()
    w1.run_once(count=5)
    store.expire_lease_for_test(target)
    w2 = EvalWorker(worker_id="w2", store=store, broker=broker, runner=sample_agent_runner)
    w2.reclaim_and_run(min_idle_seconds=0.0, count=5)
    report["worker_crash_recovery"] = {
        "run_status": store.get_run(run["run_id"])["status"],
        "w1_crashed": w1.stats["crashed"],
        "w2_steps_reused": w2.stats["steps_reused"],
        "w2_steps_inserted": w2.stats["steps_inserted"],
        "step_rows": store.count_step_executions(run["run_id"]),
        "expected_step_rows": 8,
    }

    # 3. Lost ACK after DB commit
    store, broker = SqliteStore(":memory:"), InMemoryStreamBroker()
    relay = OutboxRelay(store, broker)
    run = store.create_run(CreateRunRequest(name="ack-loss", cases=build_sample_cases()[:2]))
    target = store.list_items(run["run_id"])[0]["item_id"]
    w1 = EvalWorker(worker_id="w1", store=store, broker=broker, runner=sample_agent_runner, fault=FaultConfig(drop_ack_item_ids_once={target}))
    relay.relay_once()
    w1.run_once(count=5)
    w2 = EvalWorker(worker_id="w2", store=store, broker=broker, runner=sample_agent_runner)
    w2.reclaim_and_run(min_idle_seconds=0.0, count=5)
    report["lost_ack_after_commit"] = {
        "run_status": store.get_run(run["run_id"])["status"],
        "w1_ack_dropped": w1.stats["ack_dropped"],
        "w2_dedup_skipped": w2.stats["dedup_skipped"],
        "step_rows": store.count_step_executions(run["run_id"]),
        "expected_step_rows": 8,
        "pending_after": broker.pending_count("agenteval:jobs", "agenteval-workers"),
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
