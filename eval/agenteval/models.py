"""Data models for AgentEval runs, cases, step traces, and dual-dimension scores."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class ItemStatus(str, Enum):
    PENDING = "pending"
    CLAIMED = "claimed"
    COMPLETED = "completed"
    DEAD_LETTER = "dead_letter"


class ExpectedTrace(BaseModel):
    """Expected business outcomes and agent execution constraints for one eval case."""

    expected_route: str | None = None
    expected_tool: str | None = None
    required_tool_args: dict[str, Any] = Field(default_factory=dict)
    max_tool_calls: int | None = None
    evidence_slots: list[tuple[str, list[int]]] = Field(default_factory=list)
    expected_doc: str | None = None
    expected_pages: list[int] = Field(default_factory=list)
    expected_phrases: list[str] = Field(default_factory=list)
    should_abstain: bool = False
    expected_answer_keywords: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    case_id: str
    question: str
    tags: list[str] = Field(default_factory=list)
    expected: ExpectedTrace = Field(default_factory=ExpectedTrace)
    # Optional deterministic replay fixture used by SampleAgentRunner for demos/tests.
    metadata: dict[str, Any] = Field(default_factory=dict)


class CreateRunRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    baseline_tag: str = "v1"
    candidate_tag: str = "v2"
    max_attempts: int = Field(default=3, ge=1, le=10)
    cases: list[EvalCase] = Field(min_length=1)


class StepTrace(BaseModel):
    step_index: int
    step_name: str  # e.g. router | tool_call | evidence_check | answer_compose
    input_data: dict[str, Any] = Field(default_factory=dict)
    output_data: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    tokens: int = 0
    status: str = "ok"  # ok | error | skipped


class AgentExecution(BaseModel):
    wall_ms: float | None = None
    actual_route: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_docs: list[str] = Field(default_factory=list)
    retrieved_pages: list[int] = Field(default_factory=list)
    answer_text: str = ""
    decision: str = "supported"  # supported | review | abstain
    steps: list[StepTrace] = Field(default_factory=list)


class DualScore(BaseModel):
    # Business dimension (0.0 - 1.0)
    evidence_hit: float = 1.0
    answer_correct: float = 1.0
    abstention_ok: float = 1.0
    business_score: float = 1.0
    # Agent node execution dimension (0.0 - 1.0)
    route_ok: float = 1.0
    tool_args_ok: float = 1.0
    budget_ok: float = 1.0
    agent_score: float = 1.0
    # Overall
    passed: bool = True
    first_deviation_step: str | None = None
    first_deviation_reason: str | None = None
    total_latency_ms: float = 0.0
    total_tokens: int = 0


class ItemResult(BaseModel):
    item_id: str
    case_id: str
    question: str
    status: str
    decision: str
    answer_text: str
    score: DualScore
    steps: list[StepTrace] = Field(default_factory=list)
    attempt_count: int = 1
    worker_id: str = ""
