"""Run a REAL end-to-end evaluation of local ResearchRAG_Agent_V4 inside AgentEval.

Uses AgentEval's full Transactional Outbox -> Broker -> EvalWorker -> DualScore pipeline.
Writes a sanitized summary (no local paths or raw copyrighted passages) to docs/real_eval_sample.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agenteval import CreateRunRequest, EvalCase, EvalWorker, ExpectedTrace, InMemoryStreamBroker, OutboxRelay, SqliteStore
from agenteval.researchrag_runner import researchrag_available, run_researchrag_case


def build_real_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id="RR_OPENBMI",
            question="OpenBMI 的采样率是多少？",
            tags=["wiki", "numeric"],
            expected=ExpectedTrace(
                expected_route="wiki_card",
                max_tool_calls=8,
                expected_pages=[3],
                expected_answer_keywords=["1,000 Hz"],
            ),
            metadata={"limit": 16, "retriever": "lexical"},
        ),
        EvalCase(
            case_id="RR_UNANSWERABLE",
            question="Z9K 模型在运动想象任务上的脑电去噪信噪比是多少？",
            tags=["unanswerable", "abstention"],
            expected=ExpectedTrace(
                max_tool_calls=16,
                should_abstain=True,
            ),
            metadata={"limit": 16, "retriever": "lexical"},
        ),
        EvalCase(
            case_id="RR_ISLAM_EOG",
            question="Islam 2016 头皮脑电伪迹检测综述报告眼电（EOG）在特定任务中最高可出现多高频率？",
            tags=["eeg", "unit_confusion"],
            expected=ExpectedTrace(
                expected_route="rag_hybrid",
                max_tool_calls=24,
                expected_pages=[9],
                expected_answer_keywords=["181"],
            ),
            metadata={"limit": 24, "retriever": "lexical"},
        ),
    ]


def main() -> None:
    if not researchrag_available():
        print("ResearchRAG_Agent_V4 not detected locally; skipping real eval.")
        return

    store = SqliteStore(":memory:")
    broker = InMemoryStreamBroker()
    relay = OutboxRelay(store, broker)
    worker = EvalWorker(worker_id="rr4-worker", store=store, broker=broker, runner=run_researchrag_case)

    run = store.create_run(
        CreateRunRequest(
            name="ResearchRAG-V4 真实端到端回归",
            baseline_tag="v3",
            candidate_tag="v4",
            max_attempts=2,
            cases=build_real_cases(),
        )
    )
    relay.relay_once()
    outcomes = worker.run_once(count=10)
    replay = store.get_replay(run["run_id"])

    sanitized_items = []
    for it in replay["items"]:
        res = it["result"] or {}
        sc = res.get("score") or {}
        trace_id = None
        for st in it.get("steps") or []:
            if st["step_name"] == "router":
                trace_id = st["input_data"].get("trace_id")
        sanitized_items.append(
            {
                "case_id": it["case_id"],
                "status": it["status"],
                "decision": res.get("decision"),
                "actual_route": res.get("actual_route"),
                "tool_calls": len(res.get("tool_calls") or []),
                "pages": res.get("retrieved_pages") or [],
                "passed": sc.get("passed"),
                "business_score": sc.get("business_score"),
                "agent_score": sc.get("agent_score"),
                "first_deviation_step": sc.get("first_deviation_step"),
                "first_deviation_reason": sc.get("first_deviation_reason"),
                "latency_ms": sc.get("total_latency_ms"),
                "trace_id": trace_id,
            }
        )

    out = {
        "runner": "ResearchRAG_Agent_V4 (real subprocess)",
        "outcomes": outcomes,
        "summary": replay["run"]["summary"],
        "items": sanitized_items,
    }
    docs_dir = ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    (docs_dir / "real_eval_sample.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
