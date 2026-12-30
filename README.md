# ResearchRAG-Eval

科研文献检索、引用核验与异步评测。见 [实验记录与复现说明](EXPERIMENTS.md) · [检索引擎](src) · [评测后端](eval)

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-passing-16a34a)](#verified-metrics)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f2540.svg)](LICENSE)

**Source-grounded scientific literature retrieval, multi-step verification & citation-guard Agent for EEG research.**

This repository includes [AgentEval](eval) (asynchronous evaluation, chaos fault drills, SSE trace replay, and read-only HTTP MCP gateway).

---

## Architecture

```mermaid
flowchart TD
    Q["User Question"] --> P["plan (LangGraph 9-node graph)\nauthor/year disambiguation · 16-call budget"]
    P --> W["wiki (structured evidence cards)\n14 core papers · SHA-256 quote check"]
    W -->|"hit & verified"| A["answer_compose"]
    W -->|"missing fields"| S["MCP read-only retrieval\nFTS5/BM25 + MiniLM (384d) + RRF k=60"]
    S --> R["PDF passage supplement\npage/table coordinate extraction"]
    R --> G["evidence_guard + local DeBERTa NLI\n(ONNX CPU · threshold 0.85 · unit rules)"]
    G -->|"supported"| A
    G -->|"conflict / ambiguous"| RV["review (keep verbatim quote)"]
    G -->|"no evidence"| AB["abstain"]
    P -.->|"OTLP metadata only"| OT["OpenTelemetry / Arize Phoenix"]
```

### Design Principles
- **Evidence before fluency**: Every numeric claim binds to a verified PDF page and verbatim quote (`QUOTE_OK`).
- **Same-unit confusion guard**: Combines numeric/unit context regex (`sampling rate` vs `low-pass cutoff` / `resample`) with quantized local **DeBERTa NLI** (`ONNX Runtime`, threshold `0.85`).
- **Privacy-preserving observability**: OpenTelemetry/OpenInference exports run IDs, route tags, counts, and timings only — raw questions and copyrighted PDFs stay strictly local.
- **Clean decoupling**: Heavy retrieval/NLI runtime lives in `ResearchRAG`; async scheduling, crash recovery, and replay live in [`AgentEval`](eval).

---

## Verified Metrics (Local Corpus: 121 PDFs / 13,051 chunks)

| Evaluation Set | Scope & Budget | Key Result |
| --- | --- | --- |
| **100-question dev set** | Candidate evidence hit rate (`summarize=False`, 80/100 specify target paper) | Hybrid baseline **49/100** (2.16 avg pages) · +Cross-Encoder rerank **49/100** (2.10 pages) · +PDF supplement **99/100** (6.13 pages) |
| **52-question regression** | Lexical retrieval, 16-call budget (36 answerable + 16 unanswerable) | Target paper **21→33** · target page **16→26** · full phrases **12→21** · unanswerable abstention **16/16 (100%)** |
| **10-question holdout (`blind10`)** | Shared corpus, strict verified-quote scoring | **10/10** (median 709 ms, 5.6 avg calls) |
| **Unit & grounding suite** | Automated regression checks | **51 tests passing** locally; core guard CI runs on GitHub Actions |

---

## What's Excluded Intentionally
To respect copyright, privacy, and repository size limits, this public release excludes:
- Original research PDFs and SQLite catalog (`data/`, `*.pdf`, `*.sqlite3`)
- Local model weights and dense index (`*.onnx`, `*.npz`, `runtime_nli/`, `nli/`, `vendor/`)
- Personal query logs and telemetry traces (`runs/`, `telemetry/`, `test_traces/`)

Configure your own corpus and optional model endpoints via `.env.example`.

## Quickstart

```bash
cp .env.example .env
pip install pytest numpy pydantic
python -m pytest -v tests
```

To evaluate `ResearchRAG` asynchronously with Transactional Outbox, Redis Streams, CAS locking, and SSE replay, use the subprocess bridge inside [`AgentEval`](eval):

```bash
cd eval
python scripts/run_real_eval.py
```

## License

MIT — see [LICENSE](LICENSE).

## Local FastMCP release

Use Python 3.12 and install requirements-mcp.txt in a separate environment. This local stdio adapter needs the existing read-only corpus service and V4 runtime described in EXPERIMENTS.md. No hosted endpoint or credentials are bundled.

- Set RAG_ROOT to the absolute directory containing ResearchRAG_v2/.venv/Scripts/python.exe, ResearchRAG_v2/data/catalog.sqlite3 and ResearchRAG_release_20261217/deep_release_mcp.py.
- Set RESEARCHRAG_V4_DIR and RESEARCHRAG_PYTHON if the runtime is not adjacent to the checkout. RAG_SITE_PACKAGES optionally supplies additional dependencies to that interpreter.
- Launch the absolute path to serve_fastmcp.py with the dedicated Python executable. Use stdio, a 90 s startup timeout and 160 s tool timeout.
- Seven existing read-only literature tools are proxied. ask_researchrag runs the graph with a 16-call budget. Only supported answers are returned as conclusions. Local PDF links and excerpts may be included in tool results. Never expose this entry point on a public network.
- Run python check_fastmcp.py with the reference corpus, or pass --codex to verify the researchrag entry in the default Codex config. This checks tool discovery, OpenBMI page 3 and an abstention case.
- This entry does not publish the evaluation database, job submission or replay API.

### Streamable HTTP (local desktop)

Set RR_MCP_TOKEN to a randomly generated secret of at least 32 characters in the user environment. Keep it out of version control. With the same corpus settings as above run Python on serve_http.py. The endpoint binds only to 127.0.0.1:18763, rejects browser origins and requires Bearer authentication. Configure the following in Codex instead of the stdio entry:

```toml
[mcp_servers.researchrag]
url = "http://127.0.0.1:18763/mcp"
bearer_token_env_var = "RR_MCP_TOKEN"
startup_timeout_sec = 90
tool_timeout_sec = 160
```

Restart clients after updating the environment. Run python check_fastmcp.py --codex to test discovery and real retrieval. HTTP clients share one long-running local service. No public access or TLS termination is configured.

### Managed hosting profile

In FastMCP Gateway select this repository, main branch, Python 3.12 and entry point hosted.py:mcp. Enable authentication. No private documents or Windows runtime are needed. Run python check_hosted.py for a local protocol smoke test.

Use library_stats to check actual coverage. search_fulltext and ask_researchrag search a read-only SQLite FTS5 BM25 index in memory. Optional source filters are pdf and pmc. Results are candidates, not proof. Locations for JATS are 1-based retained paragraph numbers, not PDF pages. Evidence checks use src/evidence_guard.py and scoped literal extraction. Neural reranking, direct PDF verification and background workers remain separate. Only the abstract tools send search terms to Europe PMC.

Open corpus attribution: see [papers.json](papers.json) for authors, DOIs, article links and individual licenses. open.zlib contains extracted, whitespace-normalized body paragraphs from PMC Open Access JATS, excluding figures, tables, short paragraphs and supplements. Article licenses apply separately from code. Refresh with collect_oa.py (requests) and pack_library.py <catalog.sqlite3> locally. Review the manifest before publishing. Keep data/production.key private. Only deploy archive.enc to a trusted service with restricted access, and configure RR_LIBRARY_KEY as a production-only secret. Without that key only the open collection is loaded.
