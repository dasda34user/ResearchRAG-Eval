"""Transactional SQLite storage implementing the exact PostgreSQL schema semantics.

Guarantees:
1. Run creation writes eval_runs + eval_items + outbox_events in a single atomic transaction.
2. Step executions deduplicate via UNIQUE PRIMARY KEY step_idempotency_key.
3. Item claiming and completion use optimistic concurrency control (`WHERE version = ?`).
4. Monotonic event_id in trace_events supports SSE `Last-Event-ID` cursor resume.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .models import CreateRunRequest, EvalCase, ItemStatus, RunStatus


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


SQLITE_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id          TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    baseline_tag    TEXT NOT NULL DEFAULT 'v1',
    candidate_tag   TEXT NOT NULL DEFAULT 'v2',
    status          TEXT NOT NULL,
    total_items     INTEGER NOT NULL,
    done_items      INTEGER NOT NULL DEFAULT 0,
    passed_items    INTEGER NOT NULL DEFAULT 0,
    summary_json    TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_items (
    item_id         TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    case_id         TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    status          TEXT NOT NULL,
    version         INTEGER NOT NULL DEFAULT 0,
    worker_id       TEXT,
    lease_until     TEXT,
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    max_attempts    INTEGER NOT NULL DEFAULT 3,
    result_json     TEXT,
    error_message   TEXT,
    updated_at      TEXT NOT NULL,
    UNIQUE (run_id, case_id)
);
CREATE INDEX IF NOT EXISTS idx_eval_items_run_status ON eval_items (run_id, status);

CREATE TABLE IF NOT EXISTS outbox_events (
    outbox_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    item_id         TEXT NOT NULL REFERENCES eval_items(item_id) ON DELETE CASCADE,
    stream_name     TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending',
    attempts        INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    published_at    TEXT
);
CREATE INDEX IF NOT EXISTS idx_outbox_pending ON outbox_events (status, outbox_id);

CREATE TABLE IF NOT EXISTS step_executions (
    step_idempotency_key TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    item_id         TEXT NOT NULL REFERENCES eval_items(item_id) ON DELETE CASCADE,
    step_name       TEXT NOT NULL,
    step_index      INTEGER NOT NULL,
    input_json      TEXT NOT NULL,
    output_json     TEXT NOT NULL,
    latency_ms      REAL NOT NULL DEFAULT 0,
    tokens          INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL,
    worker_id       TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_step_exec_item ON step_executions (item_id, step_index);

CREATE TABLE IF NOT EXISTS trace_events (
    event_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    item_id         TEXT,
    event_type      TEXT NOT NULL,
    data_json       TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_trace_events_run_cursor ON trace_events (run_id, event_id);
"""


class SqliteStore:
    def __init__(self, db_path: str | Path = ":memory:", stream_name: str = "agenteval:jobs") -> None:
        self.db_path = str(db_path)
        self.stream_name = stream_name
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SQLITE_DDL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _emit_event_tx(
        self,
        conn: sqlite3.Connection,
        run_id: str,
        event_type: str,
        data: dict[str, Any],
        item_id: str | None = None,
    ) -> int:
        cur = conn.execute(
            "INSERT INTO trace_events (run_id, item_id, event_type, data_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (run_id, item_id, event_type, json.dumps(data, ensure_ascii=False), _iso(_utcnow())),
        )
        return int(cur.lastrowid)

    # ── Run + Transactional Outbox Creation ──────────────────────────────────
    def create_run(self, req: CreateRunRequest) -> dict[str, Any]:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        now = _iso(_utcnow())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """INSERT INTO eval_runs
                       (run_id, name, baseline_tag, candidate_tag, status, total_items, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (run_id, req.name, req.baseline_tag, req.candidate_tag, RunStatus.PENDING.value, len(req.cases), now, now),
                )
                for case in req.cases:
                    item_id = f"itm_{uuid.uuid4().hex[:12]}"
                    case_json = case.model_dump_json()
                    self._conn.execute(
                        """INSERT INTO eval_items
                           (item_id, run_id, case_id, payload_json, status, version, attempt_count, max_attempts, updated_at)
                           VALUES (?, ?, ?, ?, ?, 0, 0, ?, ?)""",
                        (item_id, run_id, case.case_id, case_json, ItemStatus.PENDING.value, req.max_attempts, now),
                    )
                    outbox_payload = {"run_id": run_id, "item_id": item_id, "case_id": case.case_id}
                    self._conn.execute(
                        """INSERT INTO outbox_events (run_id, item_id, stream_name, payload_json, status, created_at)
                           VALUES (?, ?, ?, ?, 'pending', ?)""",
                        (run_id, item_id, self.stream_name, json.dumps(outbox_payload, ensure_ascii=False), now),
                    )
                self._emit_event_tx(
                    self._conn,
                    run_id,
                    "run_created",
                    {"name": req.name, "total_items": len(req.cases), "candidate_tag": req.candidate_tag},
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return self.get_run(run_id)  # type: ignore[return-value]

    # ── Outbox Relay Helpers ─────────────────────────────────────────────────
    def fetch_pending_outbox(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT outbox_id, run_id, item_id, stream_name, payload_json, attempts
                   FROM outbox_events WHERE status = 'pending' ORDER BY outbox_id ASC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [
            {
                "outbox_id": r["outbox_id"],
                "run_id": r["run_id"],
                "item_id": r["item_id"],
                "stream_name": r["stream_name"],
                "payload": json.loads(r["payload_json"]),
                "attempts": r["attempts"],
            }
            for r in rows
        ]

    def mark_outbox_published(self, outbox_id: int) -> None:
        now = _iso(_utcnow())
        with self._lock:
            self._conn.execute(
                "UPDATE outbox_events SET status = 'published', attempts = attempts + 1, published_at = ? WHERE outbox_id = ?",
                (now, outbox_id),
            )

    def pending_outbox_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM outbox_events WHERE status = 'pending'").fetchone()
        return int(row[0])

    # ── Optimistic Claim / Lease / Idempotent Step / Completion ──────────────
    def is_terminal(self, item_id: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT status FROM eval_items WHERE item_id = ?", (item_id,)).fetchone()
            return row is not None and row["status"] in ("completed", "dead_letter")

    def claim_item(self, item_id: str, worker_id: str, lease_seconds: int = 30) -> dict[str, Any] | None:
        """Atomically claim a pending or lease-expired item and bump its version (CAS fence)."""
        now_dt = _utcnow()
        now = _iso(now_dt)
        lease_until = _iso(now_dt + timedelta(seconds=lease_seconds))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM eval_items WHERE item_id = ?", (item_id,)
                ).fetchone()
                if row is None:
                    self._conn.execute("ROLLBACK")
                    return None
                status = row["status"]
                if status in (ItemStatus.COMPLETED.value, ItemStatus.DEAD_LETTER.value):
                    self._conn.execute("ROLLBACK")
                    return None
                if status == ItemStatus.CLAIMED.value and row["lease_until"] and row["lease_until"] > now:
                    # Active lease held by another worker.
                    self._conn.execute("ROLLBACK")
                    return None

                expected_version = row["version"]
                new_version = expected_version + 1
                new_attempts = row["attempt_count"] + 1
                cur = self._conn.execute(
                    """UPDATE eval_items
                       SET status = ?, version = ?, worker_id = ?, lease_until = ?,
                           attempt_count = ?, updated_at = ?
                       WHERE item_id = ? AND version = ?""",
                    (
                        ItemStatus.CLAIMED.value,
                        new_version,
                        worker_id,
                        lease_until,
                        new_attempts,
                        now,
                        item_id,
                        expected_version,
                    ),
                )
                if cur.rowcount != 1:
                    self._conn.execute("ROLLBACK")
                    return None

                self._conn.execute(
                    "UPDATE eval_runs SET status = ?, updated_at = ? WHERE run_id = ? AND status = ?",
                    (RunStatus.RUNNING.value, now, row["run_id"], RunStatus.PENDING.value),
                )
                self._emit_event_tx(
                    self._conn,
                    row["run_id"],
                    "item_claimed",
                    {
                        "case_id": row["case_id"],
                        "worker_id": worker_id,
                        "version": new_version,
                        "attempt": new_attempts,
                    },
                    item_id=item_id,
                )
                self._conn.execute("COMMIT")
                return {
                    "item_id": item_id,
                    "run_id": row["run_id"],
                    "case_id": row["case_id"],
                    "case": EvalCase.model_validate_json(row["payload_json"]),
                    "version": new_version,
                    "attempt_count": new_attempts,
                    "max_attempts": row["max_attempts"],
                }
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_step_idempotent(
        self,
        *,
        run_id: str,
        item_id: str,
        case_id: str,
        step_index: int,
        step_name: str,
        input_data: dict[str, Any],
        output_data: dict[str, Any],
        latency_ms: float,
        tokens: int,
        status: str,
        worker_id: str,
    ) -> tuple[bool, dict[str, Any]]:
        """Persist a step execution using `step_idempotency_key` deduplication.

        Returns `(inserted, stored_step_record)`. If the key already exists,
        returns `(False, existing_record)` with zero duplicate side effects.
        """
        idem_key = f"{run_id}:{item_id}:{step_index}:{step_name}"
        now = _iso(_utcnow())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """INSERT OR IGNORE INTO step_executions
                       (step_idempotency_key, run_id, item_id, step_name, step_index,
                        input_json, output_json, latency_ms, tokens, status, worker_id, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        idem_key,
                        run_id,
                        item_id,
                        step_name,
                        step_index,
                        json.dumps(input_data, ensure_ascii=False),
                        json.dumps(output_data, ensure_ascii=False),
                        latency_ms,
                        tokens,
                        status,
                        worker_id,
                        now,
                    ),
                )
                inserted = cur.rowcount == 1
                row = self._conn.execute(
                    "SELECT * FROM step_executions WHERE step_idempotency_key = ?", (idem_key,)
                ).fetchone()
                if inserted:
                    self._emit_event_tx(
                        self._conn,
                        run_id,
                        "step_done",
                        {
                            "case_id": case_id,
                            "step_index": step_index,
                            "step_name": step_name,
                            "latency_ms": latency_ms,
                            "tokens": tokens,
                            "status": status,
                            "worker_id": worker_id,
                        },
                        item_id=item_id,
                    )
                self._conn.execute("COMMIT")
                return inserted, {
                    "step_idempotency_key": idem_key,
                    "step_index": row["step_index"],
                    "step_name": row["step_name"],
                    "input_data": json.loads(row["input_json"]),
                    "output_data": json.loads(row["output_json"]),
                    "latency_ms": row["latency_ms"],
                    "tokens": row["tokens"],
                    "status": row["status"],
                    "worker_id": row["worker_id"],
                }
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def complete_item_cas(
        self,
        *,
        item_id: str,
        expected_version: int,
        result_payload: dict[str, Any],
        passed: bool,
    ) -> bool:
        """Complete an item ONLY if its optimistic lock version still matches.

        Prevents a stale/zombie worker from overwriting a newer worker's result.
        """
        now = _iso(_utcnow())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """UPDATE eval_items
                       SET status = ?, version = version + 1, lease_until = NULL,
                           result_json = ?, updated_at = ?
                       WHERE item_id = ? AND version = ? AND status = ?""",
                    (
                        ItemStatus.COMPLETED.value,
                        json.dumps(result_payload, ensure_ascii=False),
                        now,
                        item_id,
                        expected_version,
                        ItemStatus.CLAIMED.value,
                    ),
                )
                if cur.rowcount != 1:
                    self._conn.execute("ROLLBACK")
                    return False

                row = self._conn.execute(
                    "SELECT run_id, case_id FROM eval_items WHERE item_id = ?", (item_id,)
                ).fetchone()
                run_id = row["run_id"]
                self._emit_event_tx(
                    self._conn,
                    run_id,
                    "item_done",
                    {
                        "case_id": row["case_id"],
                        "passed": passed,
                        "decision": result_payload.get("decision"),
                        "first_deviation_step": (result_payload.get("score") or {}).get("first_deviation_step"),
                    },
                    item_id=item_id,
                )
                self._refresh_run_tx(self._conn, run_id, now)
                self._conn.execute("COMMIT")
                return True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def dead_letter_item_cas(self, item_id: str, expected_version: int, error_message: str) -> bool:
        now = _iso(_utcnow())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """UPDATE eval_items
                       SET status = ?, version = version + 1, lease_until = NULL,
                           error_message = ?, updated_at = ?
                       WHERE item_id = ? AND version = ? AND status = ?""",
                    (
                        ItemStatus.DEAD_LETTER.value,
                        error_message,
                        now,
                        item_id,
                        expected_version,
                        ItemStatus.CLAIMED.value,
                    ),
                )
                if cur.rowcount != 1:
                    self._conn.execute("ROLLBACK")
                    return False
                row = self._conn.execute(
                    "SELECT run_id, case_id FROM eval_items WHERE item_id = ?", (item_id,)
                ).fetchone()
                run_id = row["run_id"]
                self._emit_event_tx(
                    self._conn,
                    run_id,
                    "item_dlq",
                    {"case_id": row["case_id"], "error": error_message},
                    item_id=item_id,
                )
                self._refresh_run_tx(self._conn, run_id, now)
                self._conn.execute("COMMIT")
                return True
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _refresh_run_tx(self, conn: sqlite3.Connection, run_id: str, now: str) -> None:
        items = conn.execute(
            "SELECT status, result_json FROM eval_items WHERE run_id = ?", (run_id,)
        ).fetchall()
        total = len(items)
        completed = [r for r in items if r["status"] == ItemStatus.COMPLETED.value]
        dlq = [r for r in items if r["status"] == ItemStatus.DEAD_LETTER.value]
        done = len(completed) + len(dlq)
        scores = [json.loads(r["result_json"])["score"] for r in completed if r["result_json"]]
        passed = sum(1 for s in scores if s.get("passed"))

        summary: dict[str, Any] | None = None
        new_status = RunStatus.RUNNING.value
        if done >= total:
            new_status = RunStatus.COMPLETED.value if not dlq else RunStatus.FAILED.value
            n = len(scores) or 1
            deviations: dict[str, int] = {}
            for s in scores:
                step = s.get("first_deviation_step")
                if step:
                    deviations[step] = deviations.get(step, 0) + 1
            summary = {
                "total": total,
                "completed": len(completed),
                "dead_letter": len(dlq),
                "passed": passed,
                "pass_rate": round(passed / total, 4) if total else 0.0,
                "avg_business_score": round(sum(s["business_score"] for s in scores) / n, 4) if scores else 0.0,
                "avg_agent_score": round(sum(s["agent_score"] for s in scores) / n, 4) if scores else 0.0,
                "evidence_hit_rate": round(sum(s["evidence_hit"] for s in scores) / n, 4) if scores else 0.0,
                "abstention_accuracy": round(sum(s["abstention_ok"] for s in scores) / n, 4) if scores else 0.0,
                "avg_latency_ms": round(sum(s["total_latency_ms"] for s in scores) / n, 2) if scores else 0.0,
                "total_tokens": sum(s["total_tokens"] for s in scores),
                "deviation_breakdown": deviations,
            }

        conn.execute(
            """UPDATE eval_runs
               SET status = ?, done_items = ?, passed_items = ?, summary_json = ?, updated_at = ?
               WHERE run_id = ?""",
            (new_status, done, passed, json.dumps(summary, ensure_ascii=False) if summary else None, now, run_id),
        )
        if summary is not None:
            self._emit_event_tx(conn, run_id, "run_completed", summary)

    # ── Read / Replay / SSE Cursor APIs ──────────────────────────────────────
    def expire_lease_for_test(self, item_id: str) -> None:
        past = _iso(_utcnow() - timedelta(seconds=60))
        with self._lock:
            self._conn.execute(
                "UPDATE eval_items SET lease_until = ? WHERE item_id = ?", (past, item_id)
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return {
            "run_id": row["run_id"],
            "name": row["name"],
            "baseline_tag": row["baseline_tag"],
            "candidate_tag": row["candidate_tag"],
            "status": row["status"],
            "total_items": row["total_items"],
            "done_items": row["done_items"],
            "passed_items": row["passed_items"],
            "summary": json.loads(row["summary_json"]) if row["summary_json"] else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id FROM eval_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self.get_run(r["run_id"]) for r in rows]  # type: ignore[misc]

    def list_items(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM eval_items WHERE run_id = ? ORDER BY case_id ASC", (run_id,)
            ).fetchall()
        items = []
        for r in rows:
            res = json.loads(r["result_json"]) if r["result_json"] else None
            items.append(
                {
                    "item_id": r["item_id"],
                    "run_id": r["run_id"],
                    "case_id": r["case_id"],
                    "case": json.loads(r["payload_json"]),
                    "status": r["status"],
                    "version": r["version"],
                    "worker_id": r["worker_id"],
                    "attempt_count": r["attempt_count"],
                    "max_attempts": r["max_attempts"],
                    "result": res,
                    "error_message": r["error_message"],
                }
            )
        return items

    def get_replay(self, run_id: str) -> dict[str, Any] | None:
        run = self.get_run(run_id)
        if run is None:
            return None
        items = self.list_items(run_id)
        with self._lock:
            step_rows = self._conn.execute(
                "SELECT * FROM step_executions WHERE run_id = ? ORDER BY item_id, step_index",
                (run_id,),
            ).fetchall()
        steps_by_item: dict[str, list[dict[str, Any]]] = {}
        for r in step_rows:
            steps_by_item.setdefault(r["item_id"], []).append(
                {
                    "step_idempotency_key": r["step_idempotency_key"],
                    "step_index": r["step_index"],
                    "step_name": r["step_name"],
                    "input_data": json.loads(r["input_json"]),
                    "output_data": json.loads(r["output_json"]),
                    "latency_ms": r["latency_ms"],
                    "tokens": r["tokens"],
                    "status": r["status"],
                    "worker_id": r["worker_id"],
                }
            )
        for item in items:
            item["steps"] = steps_by_item.get(item["item_id"], [])
        return {"run": run, "items": items}

    def get_events_after(self, run_id: str, last_event_id: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT event_id, run_id, item_id, event_type, data_json, created_at
                   FROM trace_events WHERE run_id = ? AND event_id > ?
                   ORDER BY event_id ASC LIMIT ?""",
                (run_id, last_event_id, limit),
            ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "run_id": r["run_id"],
                "item_id": r["item_id"],
                "event_type": r["event_type"],
                "data": json.loads(r["data_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def count_step_executions(self, run_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM step_executions WHERE run_id = ?", (run_id,)
            ).fetchone()
        return int(row[0])
