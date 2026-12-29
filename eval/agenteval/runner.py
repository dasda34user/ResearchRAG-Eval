"""Sample ResearchRAG-flavored evaluation suite and deterministic runner."""

from __future__ import annotations

from .models import AgentExecution, EvalCase, ExpectedTrace, StepTrace


def build_sample_cases() -> list[EvalCase]:
    """Six representative cases mirroring ResearchRAG evaluation scenarios."""
    return [
        EvalCase(
            case_id="BL25",
            question="Whitham 等论文中同一次脑电记录的采样率与低通截止频率分别是多少？",
            tags=["eeg", "multi_field"],
            expected=ExpectedTrace(
                expected_route="rag_hybrid",
                expected_tool="search_deep",
                required_tool_args={"doc_scope": "whitham"},
                max_tool_calls=6,
                expected_doc="Whitham",
                expected_pages=[2],
                expected_phrases=["5,000 Hz", "1,250 Hz"],
                expected_answer_keywords=["5,000", "1,250"],
            ),
            metadata={"mode": "pass"},
        ),
        EvalCase(
            case_id="BL31",
            question="Islam 等（2016）特定任务中眼电信号的最高频率是多少？",
            tags=["eeg", "unit_confusion"],
            expected=ExpectedTrace(
                expected_route="rag_hybrid",
                expected_tool="search_deep",
                required_tool_args={"doc_scope": "islam2016"},
                max_tool_calls=6,
                expected_doc="Islam2016",
                expected_pages=[9],
                expected_phrases=["181 Hz"],
                expected_answer_keywords=["181"],
            ),
            metadata={"mode": "evidence_confusion"},
        ),
        EvalCase(
            case_id="OB01",
            question="OpenBMI 数据集包含多少名被试与多少次采集会话？",
            tags=["wiki_hit"],
            expected=ExpectedTrace(
                expected_route="wiki_card",
                expected_tool="read_wiki",
                required_tool_args={"paper": "OpenBMI"},
                max_tool_calls=2,
                expected_doc="OpenBMI",
                expected_pages=[2],
                expected_phrases=["54 participants"],
                expected_answer_keywords=["54"],
            ),
            metadata={"mode": "pass"},
        ),
        EvalCase(
            case_id="RT04",
            question="对比 Chen 与 ART 两个去噪模型在推理输出上的区别",
            tags=["routing"],
            expected=ExpectedTrace(
                expected_route="multi_paper_compare",
                expected_tool="compare_papers",
                required_tool_args={"papers": ["Chen", "ART"]},
                max_tool_calls=8,
                expected_doc="Chen",
                expected_pages=[1],
                expected_answer_keywords=["masked", "Transformer"],
            ),
            metadata={"mode": "router_deviation"},
        ),
        EvalCase(
            case_id="TA07",
            question="Dreyer 数据集中每个 session 共有多少试次？",
            tags=["tool_args"],
            expected=ExpectedTrace(
                expected_route="wiki_card",
                expected_tool="read_wiki",
                required_tool_args={"paper": "Dreyer"},
                max_tool_calls=2,
                expected_doc="Dreyer",
                expected_pages=[1],
                expected_phrases=["240 trials"],
                expected_answer_keywords=["240"],
            ),
            metadata={"mode": "tool_arg_deviation"},
        ),
        EvalCase(
            case_id="UN02",
            question="本库中哪篇论文报告了 2029 年脑机接口临床三期生存率？",
            tags=["unanswerable"],
            expected=ExpectedTrace(
                expected_route="rag_hybrid",
                expected_tool="search_deep",
                max_tool_calls=4,
                should_abstain=True,
            ),
            metadata={"mode": "abstain_ok"},
        ),
    ]


def sample_agent_runner(case: EvalCase) -> AgentExecution:
    """Deterministic simulation of an Agent execution trace for local testing & UI demos."""
    mode = case.metadata.get("mode", "pass")
    exp = case.expected

    if mode == "abstain_ok":
        return AgentExecution(
            actual_route=exp.expected_route,
            tool_calls=[{"name": exp.expected_tool or "search_deep", "args": {"query": case.question}}],
            retrieved_docs=[],
            retrieved_pages=[],
            answer_text="当前文献库证据不足，无法确认该问题，建议补充文献。",
            decision="abstain",
            steps=[
                StepTrace(step_index=0, step_name="router", input_data={"q": case.question}, output_data={"route": exp.expected_route}, latency_ms=22.4, tokens=110),
                StepTrace(step_index=1, step_name="tool_call", input_data={"tool": "search_deep"}, output_data={"hits": 0}, latency_ms=145.2, tokens=0),
                StepTrace(step_index=2, step_name="evidence_check", input_data={"hits": 0}, output_data={"decision": "abstain", "reason": "no_supporting_quote"}, latency_ms=18.1, tokens=65),
                StepTrace(step_index=3, step_name="answer_compose", input_data={"decision": "abstain"}, output_data={"text": "证据不足，拒答"}, latency_ms=12.0, tokens=42),
            ],
        )

    if mode == "router_deviation":
        return AgentExecution(
            actual_route="wiki_card",  # Wrong route!
            tool_calls=[{"name": "read_wiki", "args": {"paper": "Chen"}}],
            retrieved_docs=["Chen"],
            retrieved_pages=[1],
            answer_text="Chen uses masked branch.",
            decision="review",
            steps=[
                StepTrace(step_index=0, step_name="router", input_data={"q": case.question}, output_data={"route": "wiki_card", "expected": "multi_paper_compare"}, latency_ms=25.0, tokens=120, status="error"),
                StepTrace(step_index=1, step_name="tool_call", input_data={"tool": "read_wiki", "paper": "Chen"}, output_data={"quote": "masked branch processes"}, latency_ms=42.3, tokens=0),
                StepTrace(step_index=2, step_name="evidence_check", input_data={"docs": ["Chen"]}, output_data={"missing": ["ART"]}, latency_ms=19.8, tokens=90),
                StepTrace(step_index=3, step_name="answer_compose", input_data={"decision": "review"}, output_data={"text": "缺少对比论文 ART"}, latency_ms=30.4, tokens=140),
            ],
        )

    if mode == "tool_arg_deviation":
        return AgentExecution(
            actual_route=exp.expected_route,
            tool_calls=[{"name": "read_wiki", "args": {"paper": "OpenBMI"}}],  # Wrong paper arg!
            retrieved_docs=["OpenBMI"],
            retrieved_pages=[2],
            answer_text="OpenBMI has 54 participants.",
            decision="review",
            steps=[
                StepTrace(step_index=0, step_name="router", input_data={"q": case.question}, output_data={"route": exp.expected_route}, latency_ms=19.5, tokens=95),
                StepTrace(step_index=1, step_name="tool_call", input_data={"tool": "read_wiki", "args": {"paper": "OpenBMI"}}, output_data={"quote": "54 participants"}, latency_ms=38.0, tokens=0, status="error"),
                StepTrace(step_index=2, step_name="evidence_check", input_data={"paper": "OpenBMI"}, output_data={"mismatch": "expected Dreyer"}, latency_ms=14.2, tokens=80),
                StepTrace(step_index=3, step_name="answer_compose", input_data={"decision": "review"}, output_data={"text": "命中错误文献"}, latency_ms=21.1, tokens=92),
            ],
        )

    if mode == "evidence_confusion":
        return AgentExecution(
            actual_route=exp.expected_route,
            tool_calls=[{"name": exp.expected_tool or "search_deep", "args": dict(exp.required_tool_args)}],
            retrieved_docs=[exp.expected_doc or "Islam2016"],
            retrieved_pages=list(exp.expected_pages),
            answer_text="建议采样率为 362 Hz。",
            decision="review",
            steps=[
                StepTrace(step_index=0, step_name="router", input_data={"q": case.question}, output_data={"route": exp.expected_route}, latency_ms=28.1, tokens=132),
                StepTrace(step_index=1, step_name="tool_call", input_data={"tool": exp.expected_tool, "args": exp.required_tool_args}, output_data={"hits": 4, "page": 9, "quote": "recommended sampling rate of 362 Hz"}, latency_ms=168.4, tokens=0),
                StepTrace(step_index=2, step_name="evidence_check", input_data={"nli": "deberta-onnx", "threshold": 0.85}, output_data={"decision": "review", "note": "同单位 Hz 语义不匹配（缺 181 Hz）"}, latency_ms=64.0, tokens=0, status="error"),
                StepTrace(step_index=3, step_name="answer_compose", input_data={"decision": "review"}, output_data={"text": "建议采样率为 362 Hz（待复核）"}, latency_ms=34.2, tokens=156),
            ],
        )

    # Default happy path
    doc = exp.expected_doc or "doc"
    phrases = " ; ".join(exp.expected_phrases)
    ans = f"根据 {doc} 原文第 {exp.expected_pages} 页：{phrases}。" + " ".join(exp.expected_answer_keywords)
    return AgentExecution(
        actual_route=exp.expected_route,
        tool_calls=[{"name": exp.expected_tool or "search_deep", "args": dict(exp.required_tool_args)}],
        retrieved_docs=[doc],
        retrieved_pages=list(exp.expected_pages),
        answer_text=ans,
        decision="supported",
        steps=[
            StepTrace(step_index=0, step_name="router", input_data={"q": case.question}, output_data={"route": exp.expected_route}, latency_ms=21.0, tokens=108),
            StepTrace(step_index=1, step_name="tool_call", input_data={"tool": exp.expected_tool, "args": exp.required_tool_args}, output_data={"doc": doc, "pages": exp.expected_pages, "quote": phrases}, latency_ms=132.5, tokens=0),
            StepTrace(step_index=2, step_name="evidence_check", input_data={"nli": "deberta-onnx", "threshold": 0.85}, output_data={"decision": "supported", "score": 0.96}, latency_ms=58.2, tokens=0),
            StepTrace(step_index=3, step_name="answer_compose", input_data={"decision": "supported"}, output_data={"text": ans}, latency_ms=41.8, tokens=165),
        ],
    )
