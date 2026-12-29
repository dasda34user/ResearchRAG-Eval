"""Core tests: transactional outbox, dual scoring, first deviation, replay, SSE cursor resume."""

from __future__ import annotations

from agenteval import (
    CreateRunRequest,
    EvalWorker,
    InMemoryStreamBroker,
    OutboxRelay,
    SqliteStore,
)
from agenteval.runner import build_sample_cases, sample_agent_runner


def _make_env():
    store = SqliteStore(":memory:")
    broker = InMemoryStreamBroker()
    relay = OutboxRelay(store, broker)
    worker = EvalWorker(worker_id="w1", store=store, broker=broker, runner=sample_agent_runner)
    return store, broker, relay, worker


def test_transactional_outbox_and_dual_scoring():
    store, broker, relay, worker = _make_env()
    req = CreateRunRequest(name="core-test", cases=build_sample_cases())
    run = store.create_run(req)
    assert run["status"] == "pending"
    assert store.pending_outbox_count() == 6

    relayed = relay.relay_once()
    assert relayed == 6
    assert store.pending_outbox_count() == 0

    outcomes = worker.run_once(count=10)
    assert outcomes == ["completed"] * 6
    assert broker.pending_count("agenteval:jobs", "agenteval-workers") == 0

    finished = store.get_run(run["run_id"])
    assert finished["status"] == "completed"
    summary = finished["summary"]
    assert summary["total"] == 6
    assert summary["passed"] == 3  # BL25, OB01, UN02
    assert summary["abstention_accuracy"] == 1.0
    assert summary["deviation_breakdown"] == {
        "router": 1,         # RT04
        "tool_call": 1,      # TA07
        "evidence_check": 1, # BL31
    }


def test_first_deviation_localization_and_step_replay():
    store, broker, relay, worker = _make_env()
    run = store.create_run(CreateRunRequest(name="replay-test", cases=build_sample_cases()))
    relay.relay_once()
    worker.run_once(count=10)

    replay = store.get_replay(run["run_id"])
    by_case = {it["case_id"]: it for it in replay["items"]}

    assert by_case["BL25"]["result"]["score"]["passed"] is True
    assert by_case["UN02"]["result"]["decision"] == "abstain"
    assert by_case["RT04"]["result"]["score"]["first_deviation_step"] == "router"
    assert by_case["TA07"]["result"]["score"]["first_deviation_step"] == "tool_call"
    assert by_case["BL31"]["result"]["score"]["first_deviation_step"] == "evidence_check"
    assert len(by_case["BL31"]["steps"]) == 4


def test_sse_cursor_resume_no_gaps_no_duplicates():
    store, broker, relay, worker = _make_env()
    run = store.create_run(CreateRunRequest(name="sse-test", cases=build_sample_cases()))
    relay.relay_once()
    worker.run_once(count=2)

    first_batch = store.get_events_after(run["run_id"], last_event_id=0)
    assert len(first_batch) > 0
    cursor = first_batch[-1]["event_id"]

    # Finish remaining items after simulated client disconnect
    worker.run_once(count=10)
    resumed_batch = store.get_events_after(run["run_id"], last_event_id=cursor)
    assert resumed_batch[-1]["event_type"] == "run_completed"

    all_events = store.get_events_after(run["run_id"], last_event_id=0)
    combined = first_batch + resumed_batch
    assert [e["event_id"] for e in combined] == [e["event_id"] for e in all_events]
    assert len({e["event_id"] for e in combined}) == len(all_events)
