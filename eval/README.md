# AgentEval

[Unified project](../README.md) · [Live verification](../EXPERIMENTS.md). Historical results below used separate environments.

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[Evaluation tests](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f2540.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?logo=docker&logoColor=white)](docker-compose.yml)

**Asynchronous AI Agent Evaluation, Trace Replay & Read-Only MCP Gateway Platform.**

Built to eliminate synchronous batch-evaluation blocking, state loss on worker crashes, silent duplicate side effects, and hard-to-diagnose multi-step Agent failures. Pairs cleanly with [ResearchRAG](../) via a decoupled subprocess runner (`AGENT_RUNNER=researchrag`).

---

## Architecture

```mermaid
flowchart LR
    UI["Client / Web Console"] -->|"POST /api/runs"| API["FastAPI Server"]
    UI -.->|"SSE + Last-Event-ID"| API
    API -->|"Single ACID Tx"| DB[("PostgreSQL 16 / SQLite\neval_runs · eval_items\noutbox_events · step_executions\ntrace_events")]
    DB -->|"FOR UPDATE SKIP LOCKED"| Relay["OutboxRelay"]
    Relay -->|"XADD"| MQ["Redis Streams / InMemory"]
    MQ -->|"XREADGROUP / XAUTOCLAIM"| Worker["EvalWorker\n(Idempotency Key + Version CAS)"]
    Worker -->|"DLQ on max attempts"| DLQ["Dead-Letter Stream"]
    Worker -->|"Dual Score + First Deviation"| DB
    Worker -->|"Subprocess Bridge"| RAG["ResearchRAG V4\n(or Sample Runner)"]
    RAG -.->|"HTTP JSON-RPC + Bearer\nRate Limit + traceparent"| MCP["Read-Only MCP HTTP Gateway"]
```

### Key Reliability & Security Primitives

| Layer | Mechanism | Guarantee |
| --- | --- | --- |
| Task submission | **Transactional Outbox** | `eval_runs` + `eval_items` + `outbox_events` commit atomically — no dual-write gap |
| Queue delivery | **Redis Streams** (`XREADGROUP` / `XACK` / `XAUTOCLAIM`) | Lease expiry recovery + Dead-Letter Queue (`agenteval:dlq`) |
| Step execution | **`step_idempotency_key` PK** | Duplicate redeliveries reuse stored steps with zero duplicate side effects |
| Commit fencing | **`version` CAS optimistic lock** | Stale/zombie workers cannot overwrite a newer worker's result |
| Live progress | **SSE + `Last-Event-ID` cursor** | Monotonic `event_id` resume with zero gaps and zero duplicates |
| Remote MCP (P1) | **Streamable HTTP read-only gateway** | Constant-time Bearer auth (`401`), sliding-window rate limit (`429`), allowlist (`403`), path-traversal guard (`400`), W3C `traceparent` propagation |

---

## Verified Results

### 1. Local Test Suite (`python -m pytest -v`) — **12 / 12 passed**
- Core (`test_core.py`): Transactional Outbox, dual-dimension scoring, first-deviation node localization, SSE cursor resume without gaps/duplicates.
- Chaos fault injection (`test_chaos.py`):
  - **3× duplicate delivery**: 6 completed, 12 duplicate messages skipped, `24 / 24` step rows (zero duplicates), `0` pending.
  - **Worker crash + lease takeover**: Worker 1 crashed after step 1; Worker 2 reclaimed via `XAUTOCLAIM`, reused `2` steps and executed remaining `2` steps (`8 / 8` total).
  - **Lost ACK after DB commit**: Redelivered message deduplicated cleanly (`1` skipped), `8 / 8` step rows, `0` pending.
  - **Stale/zombie CAS fence**: Outdated `version=1` rejected; valid `version=2` committed.
  - **Exhausted retries**: Moved cleanly to `dead_letter` and broker DLQ.
- Remote MCP HTTP gateway contract (`test_mcp_http.py`): `401` missing/bad Bearer, `200` + `traceparent` echo, `403` write-tool block, `400` path-traversal block, `429` rate limit with `Retry-After`.

### 2. Real `ResearchRAG_Agent_V4` End-to-End Run (`docs/real_eval_sample.json`)

Executed live through `OutboxRelay → StreamBroker → EvalWorker → DualScore` against the local read-only corpus (`RR4_TEST=1` disables external upload):

| Case ID | Route | Tool Calls | Decision | Evidence Hit | Abstention | Latency | Deviation |
| --- | --- | ---: | --- | :---: | :---: | ---: | --- |
| `RR_OPENBMI` | `wiki_card` | 0 | `supported` | 1.0 | 1.0 | 2928 ms | — |
| `RR_UNANSWERABLE` | `rag_lexical` | 1 | `abstain` | 1.0 | 1.0 | 191 ms | — |
| `RR_ISLAM_EOG` | `rag_lexical` | 10 | `review` | 1.0 | 1.0 | 3596 ms | `router` (expected `rag_hybrid`) |

### 3. Live Docker Compose Full-Stack E2E (PostgreSQL 16 + Redis 7 + MCP HTTP) — **PASSED**

Verified against 6 real containers (`postgres:16-alpine`, `redis:7-alpine`, `api`, `relay`, `worker`, `mcp-http`):
- `POST /api/runs` → `201` (`run_7fa93ac5a3e0`), `outbox_events` = **`6 / 6 published`**
- Redis Streams `XPENDING agenteval:jobs agenteval-workers` = **`0`** (all XACKed)
- PostgreSQL 16 `step_executions` = **`24 / 24`** rows (`completed`, `abstention_accuracy = 1.0`, `deviation_breakdown = {router: 1, tool_call: 1, evidence_check: 1}`)
- Live FastAPI SSE resume (`Last-Event-ID: 20`) returned exact **`18` tail events** out of `38` total (zero gaps, zero duplicates)
- Read-only `mcp-http` container: unauth **`401`**, valid Bearer **`200`** + `X-Trace-Id` echoed, write tool **`403`**

> Fault-injection chaos tests (`3× duplicate delivery`, `crash takeover`, `ACK loss`, `zombie CAS`, `DLQ`) run deterministically in CI on the semantic-equivalent SQLite + InMemoryStreamBroker harness.

---

## Quickstart

### A. Zero-dependency local mode (run right now)

```bash
# 1. Run all unit, chaos, and MCP HTTP contract tests
python -m pytest -v

# 2. Print structured chaos drill report
python scripts/run_chaos.py

# 3. Launch local Web replay console (http://127.0.0.1:8788)
python -m agenteval.demo_server

# 4. Run optional read-only HTTP MCP gateway (http://127.0.0.1:8090/mcp)
MCP_API_TOKEN=dev-secret python -m agenteval.mcp_http
```

### B. Full Docker Compose stack (PostgreSQL 16 + Redis 7 + API + Relay + Worker + MCP HTTP)

```bash
cp .env.example .env
# Edit POSTGRES_PASSWORD and MCP_API_TOKEN in .env
docker compose up --build
# Open http://127.0.0.1:8000
```

### C. Cloud Deployment (Render Blueprint)
Connect your GitHub repository to Render and import `render.yaml` (secrets are auto-generated or injected via dashboard).

---

## Repository Layout

```text
AgentEval/
├── agenteval/
│   ├── api.py                 # FastAPI REST + SSE Last-Event-ID endpoint
│   ├── demo_server.py         # Zero-dependency stdlib demo & replay UI
│   ├── engine.py              # OutboxRelay, EvalWorker, FaultConfig
│   ├── models.py              # Pydantic contracts & DualScore schema
│   ├── scoring.py             # Business + Agent scoring & first-deviation detector
│   ├── store.py / pg_store.py # SQLite harness & PostgreSQL 16 (SKIP LOCKED)
│   ├── broker.py / redis_broker.py # In-memory & Redis Streams adapters
│   ├── researchrag_runner.py  # Isolated subprocess bridge to ResearchRAG_Agent_V4
│   ├── mcp_http.py            # Remote read-only HTTP MCP gateway (auth/rate-limit/trace)
│   ├── worker_main.py         # Relay & Worker entrypoints for Docker Compose
│   └── static/index.html      # Single-page live SSE & step replay UI
├── sql/schema_pg.sql          # Production PostgreSQL 16 DDL
├── scripts/
│   ├── run_chaos.py           # Fault-injection verification report
│   └── run_real_eval.py       # Real ResearchRAG V4 end-to-end eval runner
├── tests/                     # Core, chaos, and MCP HTTP contract suites
├── docs/real_eval_sample.json # Sanitized live eval summary (no raw PDFs/paths)
├── .github/workflows/ci.yml   # GitHub Actions CI
├── Dockerfile / Dockerfile.mcp / docker-compose.yml / render.yaml
├── .env.example / .gitignore / .dockerignore / LICENSE
└── requirements.txt
```

## License

MIT — see [LICENSE](LICENSE). Model weights, local corpora, and raw PDFs are intentionally excluded from this repository.
