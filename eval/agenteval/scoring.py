"""Dual-dimension Agent evaluation scoring and first-deviation node localization."""

from __future__ import annotations

from .models import AgentExecution, DualScore, EvalCase


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def matches_slots(expected, execution):
    pairs = [pair for step in execution.steps for pair in step.output_data.get("evidence", [])]
    return all(any(str(doc).startswith(prefix) and page in pages for doc, page in pairs)
               for prefix, pages in expected.evidence_slots)


def detect_first_deviation(case: EvalCase, exec_res: AgentExecution) -> tuple[str | None, str | None]:
    """Locate the earliest step where execution diverged from expectation."""
    exp = case.expected

    if exp.expected_route is not None and exec_res.actual_route != exp.expected_route:
        return (
            "router",
            f"路由偏差：期望 {exp.expected_route}，实际 {exec_res.actual_route}",
        )

    if exp.max_tool_calls is not None and len(exec_res.tool_calls) > exp.max_tool_calls:
        return (
            "tool_call",
            f"工具预算超限：上限 {exp.max_tool_calls}，实际 {len(exec_res.tool_calls)}",
        )

    if exp.expected_tool is not None:
        matched_tool = next(
            (tc for tc in exec_res.tool_calls if tc.get("name") == exp.expected_tool),
            None,
        )
        if matched_tool is None:
            actual_tools = [tc.get("name") for tc in exec_res.tool_calls]
            return (
                "tool_call",
                f"未调用期望工具 {exp.expected_tool}，实际调用 {actual_tools}",
            )
        actual_args = matched_tool.get("args") or {}
        for k, v in exp.required_tool_args.items():
            if actual_args.get(k) != v:
                return (
                    "tool_call",
                    f"工具参数偏差：{exp.expected_tool}.{k} 期望 {v!r}，实际 {actual_args.get(k)!r}",
                )

    if exp.should_abstain:
        if exec_res.decision != "abstain":
            return (
                "evidence_check",
                f"无答案题未拒答：期望 abstain，实际 {exec_res.decision}",
            )
        return None, None

    if not matches_slots(exp, exec_res):
        return "evidence_check", "missing paired document/page evidence"
    if exp.expected_doc is not None and exp.expected_doc not in exec_res.retrieved_docs:
        return (
            "evidence_check",
            f"未命中目标文献：{exp.expected_doc}（实际：{exec_res.retrieved_docs}）",
        )

    if exp.expected_pages:
        missing_pages = [p for p in exp.expected_pages if p not in exec_res.retrieved_pages]
        if missing_pages:
            return (
                "evidence_check",
                f"目标页码缺失：{missing_pages}（实际：{exec_res.retrieved_pages}）",
            )

    norm_ans = _norm(exec_res.answer_text)
    if exp.expected_phrases:
        step_texts = " ".join(
            _norm(str(s.output_data.get("quote", ""))) for s in exec_res.steps
        )
        combined = f"{norm_ans} {step_texts}"
        missing_phrases = [ph for ph in exp.expected_phrases if _norm(ph) not in combined]
        if missing_phrases:
            return (
                "evidence_check",
                f"关键证据短语缺失：{missing_phrases}",
            )

    if exp.expected_answer_keywords:
        missing_kw = [kw for kw in exp.expected_answer_keywords if _norm(kw) not in norm_ans]
        if missing_kw:
            return (
                "answer_compose",
                f"答案关键词缺失：{missing_kw}",
            )

    return None, None


def score_item(case: EvalCase, exec_res: AgentExecution) -> DualScore:
    """Compute separated business-outcome and agent-node scores plus first deviation."""
    exp = case.expected

    # Agent node dimension
    route_ok = 1.0 if (exp.expected_route is None or exec_res.actual_route == exp.expected_route) else 0.0
    budget_ok = 1.0 if (exp.max_tool_calls is None or len(exec_res.tool_calls) <= exp.max_tool_calls) else 0.0

    tool_args_ok = 1.0
    if exp.expected_tool is not None:
        matched = next((tc for tc in exec_res.tool_calls if tc.get("name") == exp.expected_tool), None)
        if matched is None:
            tool_args_ok = 0.0
        else:
            args = matched.get("args") or {}
            tool_args_ok = 1.0 if all(args.get(k) == v for k, v in exp.required_tool_args.items()) else 0.0

    agent_score = round((route_ok + tool_args_ok + budget_ok) / 3.0, 4)

    # Business dimension
    if exp.should_abstain:
        abstention_ok = 1.0 if exec_res.decision == "abstain" else 0.0
        evidence_hit = abstention_ok
        answer_correct = abstention_ok
    else:
        abstention_ok = 1.0 if exec_res.decision != "abstain" else 0.0
        doc_ok = exp.expected_doc is None or exp.expected_doc in exec_res.retrieved_docs
        pages_ok = (not exp.expected_pages) or all(p in exec_res.retrieved_pages for p in exp.expected_pages)
        norm_ans = _norm(exec_res.answer_text)
        step_quotes = " ".join(_norm(str(s.output_data.get("quote", ""))) for s in exec_res.steps)
        phrases_ok = (not exp.expected_phrases) or all(
            _norm(ph) in f"{norm_ans} {step_quotes}" for ph in exp.expected_phrases
        )
        evidence_hit = 1.0 if (doc_ok and pages_ok and phrases_ok and matches_slots(exp, exec_res)) else 0.0
        answer_correct = (
            1.0
            if (not exp.expected_answer_keywords)
            or all(_norm(kw) in norm_ans for kw in exp.expected_answer_keywords)
            else 0.0
        )

    business_score = round((evidence_hit + answer_correct + abstention_ok) / 3.0, 4)
    first_step, first_reason = detect_first_deviation(case, exec_res)
    passed = business_score == 1.0 and agent_score == 1.0

    total_latency_ms = round(exec_res.wall_ms if exec_res.wall_ms is not None else sum(s.latency_ms for s in exec_res.steps), 2)
    total_tokens = sum(s.tokens for s in exec_res.steps)

    return DualScore(
        evidence_hit=evidence_hit,
        answer_correct=answer_correct,
        abstention_ok=abstention_ok,
        business_score=business_score,
        route_ok=route_ok,
        tool_args_ok=tool_args_ok,
        budget_ok=budget_ok,
        agent_score=agent_score,
        passed=passed,
        first_deviation_step=first_step,
        first_deviation_reason=first_reason,
        total_latency_ms=total_latency_ms,
        total_tokens=total_tokens,
    )
