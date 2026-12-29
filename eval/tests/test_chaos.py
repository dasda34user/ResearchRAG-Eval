"""Chaos fault-injection tests verifying reliability invariants:

1. Duplicate delivery: step_idempotency_key prevents duplicate step rows and double execution.
2. Worker crash mid-execution: lease expires, standby worker reclaims & finishes cleanly.
3. Lost ACK after commit: redelivered message is deduplicated cleanly with zero duplicate records.
4. Stale/zombie worker CAS fence: outdated version cannot overwrite newer worker's result.
5. Exhausted retries: item moves cleanly to dead_letter + broker DLQ.
"""

from __future__ import annotations

from agenteval import (
    CreateRunRequest,
    EvalWorker,
    FaultConfig,
    InMemoryStreamBroker,
    OutboxRelay,
    SqliteStore,
)
from agenteval.runner import build_sample_cases, sample_agent_runner


def test_fault_1_duplicate_delivery_is_idempotent():
    store = SqliteStore(":memory:")
    broker = InMemoryStreamBroker()
    # Inject 2 extra duplicate copies of every outbox message (3x total delivery!)
    relay = OutboxRelay(store, broker, fault=FaultConfig(duplicate_publish_count=2))
    worker = EvalWorker(worker_id="w1", store=store, broker=broker, runner=sample_agent_runner)

    run = store.create_run(CreateRunRequest(name="dup-drill", cases=build_sample_cases()))
    relay.relay_once()
    outcomes = worker.run_once(count=30)

    assert outcomes.count("completed") == 6
    assert outcomes.count("skipped") == 12
    assert worker.stats["dedup_skipped"] == 12
    assert store.count_step_executions(run["run_id"]) == 24  # 6 cases * 4 steps, zero duplicates!
    assert broker.pending_count("agenteval:jobs", "agenteval-workers") == 0
    assert store.get_run(run["run_id"])["status"] == "completed"


def test_fault_2_worker_crash_and_lease_recovery():
    store = SqliteStore(":memory:")
    broker = InMemoryStreamBroker()
    relay = OutboxRelay(store, broker)

    run = store.create_run(CreateRunRequest(name="crash-drill", cases=build_sample_cases()[:2]))
    target_item_id = store.list_items(run["run_id"])[0]["item_id"]

    # Worker 1 crashes after persisting step 1 (leaving message unacked in PEL)
    fault = FaultConfig(crash_item_ids_once={target_item_id}, crash_after_step_index=1)
    w1 = EvalWorker(worker_id="w1", store=store, broker=broker, runner=sample_agent_runner, fault=fault)
    relay.relay_once()
    outcomes_w1 = w1.run_once(count=5)
    assert "crashed" in outcomes_w1
    assert broker.pending_count("agenteval:jobs", "agenteval-workers") == 1

    # Simulate lease expiration -> Worker 2 reclaims message via XAUTOCLAIM & finishes it
    store.expire_lease_for_test(target_item_id)
    w2 = EvalWorker(worker_id="w2", store=store, broker=broker, runner=sample_agent_runner)
    outcomes_w2 = w2.reclaim_and_run(min_idle_seconds=0.0, count=5)

    assert outcomes_w2 == ["completed"]
    assert w2.stats["steps_reused"] == 2  # steps 0 and 1 reused via idempotency key!
    assert w2.stats["steps_inserted"] == 2  # steps 2 and 3 persisted cleanly
    assert store.count_step_executions(run["run_id"]) == 8  # 2 cases * 4 steps, zero duplicates!
    assert store.get_run(run["run_id"])["status"] == "completed"
    assert broker.pending_count("agenteval:jobs", "agenteval-workers") == 0


def test_fault_3_lost_ack_after_db_commit():
    store = SqliteStore(":memory:")
    broker = InMemoryStreamBroker()
    relay = OutboxRelay(store, broker)

    run = store.create_run(CreateRunRequest(name="ack-loss-drill", cases=build_sample_cases()[:2]))
    target_item_id = store.list_items(run["run_id"])[0]["item_id"]

    fault = FaultConfig(drop_ack_item_ids_once={target_item_id})
    w1 = EvalWorker(worker_id="w1", store=store, broker=broker, runner=sample_agent_runner, fault=fault)
    relay.relay_once()
    outcomes_w1 = w1.run_once(count=5)
    assert "ack_dropped" in outcomes_w1
    assert broker.pending_count("agenteval:jobs", "agenteval-workers") == 1
    assert store.get_run(run["run_id"])["status"] == "completed"  # already committed!

    # Redelivered message arrives at Worker 2 -> cleanly skipped & ACKed
    w2 = EvalWorker(worker_id="w2", store=store, broker=broker, runner=sample_agent_runner)
    outcomes_w2 = w2.reclaim_and_run(min_idle_seconds=0.0, count=5)
    assert outcomes_w2 == ["skipped"]
    assert w2.stats["dedup_skipped"] == 1
    assert store.count_step_executions(run["run_id"]) == 8
    assert broker.pending_count("agenteval:jobs", "agenteval-workers") == 0


def test_stale_worker_cas_cannot_overwrite_new_result():
    store = SqliteStore(":memory:")
    run = store.create_run(CreateRunRequest(name="cas-drill", cases=build_sample_cases()[:1]))
    item_id = store.list_items(run["run_id"])[0]["item_id"]

    claim_old = store.claim_item(item_id, "zombie-worker", lease_seconds=30)
    assert claim_old is not None and claim_old["version"] == 1

    # Lease expires and new worker takes over (bumps version -> 2)
    store.expire_lease_for_test(item_id)
    claim_new = store.claim_item(item_id, "healthy-worker", lease_seconds=30)
    assert claim_new is not None and claim_new["version"] == 2

    # Zombie worker tries to commit with stale version=1 -> MUST be rejected!
    stale_ok = store.complete_item_cas(
        item_id=item_id,
        expected_version=claim_old["version"],
        result_payload={"decision": "abstain", "score": {"passed": False}},
        passed=False,
    )
    assert stale_ok is False

    # Healthy worker commits with version=2 -> MUST succeed!
    new_ok = store.complete_item_cas(
        item_id=item_id,
        expected_version=claim_new["version"],
        result_payload={"decision": "supported", "score": {"passed": True, "business_score": 1.0, "agent_score": 1.0, "evidence_hit": 1.0, "abstention_ok": 1.0, "total_latency_ms": 10.0, "total_tokens": 50}},
        passed=True,
    )
    assert new_ok is True
    assert store.list_items(run["run_id"])[0]["result"]["decision"] == "supported"


def test_dead_letter_after_max_attempts():
    store = SqliteStore(":memory:")
    broker = InMemoryStreamBroker()
    relay = OutboxRelay(store, broker)

    def always_boom(_case):
        raise RuntimeError("downstream LLM 500")

    run = store.create_run(CreateRunRequest(name="dlq-drill", max_attempts=2, cases=build_sample_cases()[:1]))
    item_id = store.list_items(run["run_id"])[0]["item_id"]
    worker = EvalWorker(worker_id="w1", store=store, broker=broker, runner=always_boom)

    relay.relay_once()
    assert worker.run_once(count=1) == ["retryable_error"]
    store.expire_lease_for_test(item_id)
    assert worker.reclaim_and_run(min_idle_seconds=0.0, count=1) == ["dlq"]

    assert len(broker.dlq) == 1
    assert store.list_items(run["run_id"])[0]["status"] == "dead_letter"
    assert store.get_run(run["run_id"])["status"] == "failed"
def test_early_reclaim_does_not_drop_pending_message():
    store=SqliteStore(":memory:")
    broker=InMemoryStreamBroker()
    run=store.create_run(CreateRunRequest(name="early-reclaim",cases=build_sample_cases()[:1]))
    item=store.list_items(run["run_id"])[0]["item_id"]
    worker=EvalWorker(worker_id="owner",store=store,broker=broker,runner=sample_agent_runner,
                      fault=FaultConfig(crash_item_ids_once={item}))
    OutboxRelay(store,broker).relay_once()
    assert worker.run_once()==["crashed"]
    assert worker.reclaim_and_run()==["leased"]
    assert broker.pending_count(worker.stream_name,worker.group_name)==1
    store.expire_lease_for_test(item)
    assert worker.reclaim_and_run()==["completed"]
