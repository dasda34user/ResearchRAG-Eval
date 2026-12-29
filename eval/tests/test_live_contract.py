from agenteval.models import EvalCase, AgentExecution, ExpectedTrace, StepTrace
from agenteval.researchrag_runner import observed_route
from agenteval.scoring import score_item


def test_observed_not_inferred():
    assert observed_route([["search", "first_search"]], []) == "unknown"
    assert observed_route([["locate", "not_found"]], []) == "locate_not_found"
    assert (
        observed_route([], [dict(effective="hybrid", requested="rerank")])
        == "rag_hybrid"
    )
    assert (
        observed_route([], [dict(effective="lexical"), dict(effective="hybrid")])
        == "rag_mixed"
    )


def test_document_page_pairs_and_timing():
    case = EvalCase(
        case_id="a",
        question="q",
        expected=ExpectedTrace(evidence_slots=[("doc1", [3])]),
    )
    result = AgentExecution(
        wall_ms=83,
        steps=[
            StepTrace(
                step_name="evidence_check",
                step_index=0,
                output_data={"evidence": [["doc1", 2], ["doc2", 3]]},
            )
        ],
    )
    score = score_item(case, result)
    assert not score.passed and score.total_latency_ms == 83
    result.steps[0].output_data["evidence"].append(["doc1", 3])
    assert score_item(case, result).passed


def test_reclaim_continues_after_scan_without_claims():
    from unittest.mock import Mock
    from agenteval.redis_broker import RedisStreamBroker
    broker = RedisStreamBroker.__new__(RedisStreamBroker)
    broker.client = Mock()
    broker._claim_cursor = {}
    broker.client.xautoclaim.side_effect = [("71-0", [], []), ("0-0", [], [])]
    for _ in range(2):
        broker.xautoclaim("s", "g", "worker", 30, 1)
    assert broker.client.xautoclaim.call_args.kwargs["start_id"] == "71-0"
