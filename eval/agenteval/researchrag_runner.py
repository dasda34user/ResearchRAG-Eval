"""Real subprocess bridge connecting AgentEval workers to local ResearchRAG_Agent_V4.

Why subprocess?
- Keeps AgentEval lightweight (no torch/onnxruntime/pymupdf imported in the worker core).
- Isolates heavy model memory and enforces hard per-case timeouts.
- Gracefully falls back or skips when local ResearchRAG assets are absent (e.g. GitHub CI).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from .models import AgentExecution, EvalCase, StepTrace

DEFAULT_V4_DIR = Path(os.getenv("RESEARCHRAG_V4_DIR", str(Path(__file__).resolve().parents[3] / "ResearchRAG_Agent_V4")))
DEFAULT_V4_PY = Path(
    os.getenv("RESEARCHRAG_PYTHON", str(DEFAULT_V4_DIR / ".trace" / "Scripts" / "python.exe"))
)

_CHILD_SCRIPT = r"""
import json, sys, os
from pathlib import Path

v4_dir = Path(sys.argv[1])
payload = json.loads(sys.stdin.read())
sys.path.insert(0, str(v4_dir))

sys.path.insert(0, str(v4_dir / "evidence_wiki"))
import importlib.util
spec = importlib.util.spec_from_file_location("unified", Path(sys.argv[2]) / "unified.py")
module = importlib.util.module_from_spec(spec)
sys.modules["unified"] = module
import agent  # Load the runtime's graph dependencies before optional site packages.
if os.getenv("RAG_SITE_PACKAGES"):
    sys.path.append(os.environ["RAG_SITE_PACKAGES"])
spec.loader.exec_module(module)
from unified import Unified
from transport import MCP

q = payload["question"]
limit = int(payload.get("limit", 16))
retriever = payload.get("retriever", "lexical")
papers = payload.get("papers") or None
doc_map = payload.get("doc_map") or None

with MCP(int(payload.get("timeout", 90))) as client:
    agent = Unified(
        client,
        q,
        papers=papers,
        doc_map=doc_map,
        limit=limit,
        retriever=retriever,
        summarize=True,
    )
    res = agent.run()
    if res.get("status") not in ("finished", "budget_or_timeout"):
        raise RuntimeError("Graph failed: " + str(res.get("status")))

ans = res.get("answer") or {}
targets = ans.get("targets") or []
docs, pages, quotes = [], [], []
for t in targets:
    for f in t.get("fields") or []:
        if f.get("doc") and f["doc"] not in docs:
            docs.append(f["doc"])
        if f.get("page") is not None and f["page"] not in pages:
            pages.append(int(f["page"]))
        if f.get("quote"):
            quotes.append(str(f["quote"])[:240])

calls = [
    {"name": c.get("tool"), "args": c.get("args") or {}, "hits": c.get("hits", 0), "status": c.get("status")}
    for c in (res.get("calls") or [])
]
node_events = [
    e for e in (res.get("events") or [])
    if isinstance(e, list) and len(e) >= 2
]
raw_summary = ans.get("summary")
if isinstance(raw_summary, list):
    summary_text = "\n".join(str(x) for x in raw_summary)
else:
    summary_text = str(raw_summary or "")

out = {
    "status": res.get("status"),
    "trace_id": res.get("trace_id"),
    "wall_ms": res.get("wall_ms", 0.0),
    "decision": ans.get("decision") or "review",
    "summary": summary_text,
    "docs": docs,
    "pages": sorted(pages),
    "quotes": quotes[:6],
    "calls": calls,
    "node_events": node_events,
    "retrieval": [e for e in res["events"] if isinstance(e, dict) and e.get("kind") == "retrieval"],
    "evidence": [[f.get("doc"), f.get("page")] for t in targets for f in t.get("fields", [])],
    "usage": res.get("usage") or {},
}
print(json.dumps(out, ensure_ascii=False))
"""


def researchrag_available(
    v4_dir: Path | None = None, python_exe: Path | None = None
) -> bool:
    d = v4_dir or DEFAULT_V4_DIR
    py = python_exe or DEFAULT_V4_PY
    return (d / "unified.py").exists() and py.exists()


def observed_route(events, retrieval):
    modes = {e["effective"] for e in retrieval}
    if len(modes) > 1:
        return "rag_mixed"
    if modes:
        return "rag_" + next(iter(modes))
    if any(e[1] == "wiki_covered" for e in events):
        return "wiki_card"
    for event in events:
        if event[1] in ("not_found", "ambiguous"):
            return "locate_" + event[1]
    return "unknown"


def run_researchrag_case(
    case: EvalCase,
    *,
    v4_dir: Path | None = None,
    python_exe: Path | None = None,
    timeout_seconds: int = 120,
) -> AgentExecution:
    """Execute one EvalCase against local ResearchRAG_Agent_V4 and return normalized trace."""
    d = v4_dir or DEFAULT_V4_DIR
    py = python_exe or DEFAULT_V4_PY
    if not researchrag_available(d, py):
        raise RuntimeError(f"ResearchRAG V4 not found at {d} / {py}")

    req_payload = {
        "question": case.question,
        "limit": case.expected.max_tool_calls or case.metadata.get("limit", 16),
        "retriever": case.metadata.get("retriever", "lexical"),
        "papers": case.metadata.get("papers"),
        "doc_map": case.metadata.get("doc_map"),
        "timeout": min(90, timeout_seconds - 5),
    }

    t0 = time.perf_counter()
    env = {k: v for k, v in os.environ.items() if k not in {"DATABASE_URL", "PG_DSN", "REDIS_URL"}}
    env["RR4_TEST"] = "1"  # Disable external Phoenix upload during automated evals
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [str(py), "-B", "-c", _CHILD_SCRIPT, str(d), str(Path(__file__).resolve().parents[2] / "src")],
        input=json.dumps(req_payload, ensure_ascii=False),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout_seconds,
        env=env,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"ResearchRAG subprocess failed ({proc.returncode}): {proc.stderr[-400:]}")

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("ResearchRAG subprocess produced empty stdout")
    raw = json.loads(lines[-1])

    calls = raw.get("calls") or []
    node_events = raw.get("node_events") or []
    docs = raw.get("docs") or []
    pages = raw.get("pages") or []
    quotes = raw.get("quotes") or []
    usage = raw.get("usage") or {}
    total_tokens = int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))

    wall_ms = float(raw.get("wall_ms") or elapsed_ms)
    per_step_ms = 0.0  # No synthetic per-node measurements.
    actual_route = observed_route(node_events, raw["retrieval"])
    decision = raw.get("decision") or "review"

    steps = [
        StepTrace(
            step_index=0,
            step_name="router",
            input_data={"q": case.question, "trace_id": raw.get("trace_id")},
            output_data={"route": actual_route, "total_ms": wall_ms, "retrieval": raw["retrieval"], "node_events": [e[:2] for e in node_events[:8]]},
            latency_ms=per_step_ms,
            tokens=total_tokens,
            status="ok",
        ),
        StepTrace(
            step_index=1,
            step_name="tool_call",
            input_data={"limit": req_payload["limit"], "retriever": req_payload["retriever"]},
            output_data={"tool_calls": len(calls), "tools": [c.get("name") for c in calls[:6]]},
            latency_ms=per_step_ms,
            tokens=0,
            status="ok",
        ),
        StepTrace(
            step_index=2,
            step_name="evidence_check",
            input_data={"docs": docs[:5], "pages": pages[:10]},
            output_data={"decision": decision, "evidence": raw["evidence"], "quote": " | ".join(quotes[:2])},
            latency_ms=per_step_ms,
            tokens=0,
            status="ok" if decision in ("supported", "abstain") else "error",
        ),
        StepTrace(
            step_index=3,
            step_name="answer_compose",
            input_data={"decision": decision, "trace_id": raw.get("trace_id")},
            output_data={"summary": (raw.get("summary") or "")[:240], "trace_id": raw.get("trace_id")},
            latency_ms=per_step_ms,
            tokens=0,
            status="ok",
        ),
    ]

    return AgentExecution(
        actual_route=actual_route, wall_ms=wall_ms,
        tool_calls=[{"name": c.get("name"), "args": c.get("args") or {}} for c in calls],
        retrieved_docs=docs,
        retrieved_pages=pages,
        answer_text=raw.get("summary") or "",
        decision=decision,
        steps=steps,
    )
