"""FastAPI entrypoint for AgentEval (Docker / PostgreSQL 16 + Redis 7 production mode).

Supports:
- POST /api/runs             Submit async evaluation batch (Transactional Outbox)
- GET  /api/runs             List recent evaluation runs
- GET  /api/runs/{run_id}    Get run status & dual-dimension summary
- GET  /api/runs/{id}/replay Step-by-step replay & first deviation localization
- GET  /api/runs/{id}/stream SSE progress stream with `Last-Event-ID` cursor resume
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse

from .models import CreateRunRequest
from .pg_store import PostgresStore
from .runner import build_sample_cases
from .store import SqliteStore

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _make_store():
    dsn = os.getenv("DATABASE_URL")
    if dsn and dsn.startswith("postgres"):
        store = PostgresStore(dsn)
        store.init_schema()
        return store
    db_path = os.getenv("SQLITE_PATH", str(Path(__file__).resolve().parents[1] / "agenteval.db"))
    return SqliteStore(db_path)


app = FastAPI(title="AgentEval", version="0.1.0")
store = _make_store()


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/api/sample-cases")
def sample_cases():
    return [c.model_dump() for c in build_sample_cases()]


@app.post("/api/runs", status_code=201)
def create_run(req: CreateRunRequest):
    return store.create_run(req)


@app.get("/api/runs")
def list_runs(limit: int = Query(default=30, ge=1, le=200)):
    return store.list_runs(limit=limit)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return run


@app.get("/api/runs/{run_id}/replay")
def get_replay(run_id: str):
    data = store.get_replay(run_id)
    if data is None:
        raise HTTPException(status_code=404, detail="run not found")
    return data


@app.get("/api/runs/{run_id}/stream")
async def stream_run(
    run_id: str,
    last_event_id_header: str | None = Header(default=None, alias="Last-Event-ID"),
    last_event_id: int = Query(default=0, ge=0),
):
    if store.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="run not found")
    cursor = int(last_event_id_header) if last_event_id_header and last_event_id_header.isdigit() else last_event_id

    async def event_gen() -> AsyncGenerator[str, None]:
        cur = cursor
        idle_ticks = 0
        while idle_ticks < 120:
            events = store.get_events_after(run_id, last_event_id=cur, limit=100)
            if events:
                idle_ticks = 0
                for ev in events:
                    cur = ev["event_id"]
                    yield f"id: {cur}\nevent: {ev['event_type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    if ev["event_type"] == "run_completed":
                        return
            else:
                idle_ticks += 1
                yield ": keepalive\n\n"
                await asyncio.sleep(0.5)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
