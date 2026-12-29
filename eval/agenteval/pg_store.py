"""Production PostgreSQL 16 storage adapter using psycopg3.

Implements the exact same contract as SqliteStore with row-level locking
(`FOR UPDATE SKIP LOCKED`) for multi-relay deployments.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .models import CreateRunRequest, EvalCase, ItemStatus, RunStatus


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class PostgresStore:
    def __init__(self, dsn: str, stream_name: str = "agenteval:jobs") -> None:
        import psycopg
        from psycopg.rows import dict_row

        self.dsn = dsn
        self.stream_name = stream_name
        self._psycopg = psycopg
        self._dict_row = dict_row

    def _connect(self):
        return self._psycopg.connect(self.dsn, row_factory=self._dict_row)

    def init_schema(self, ddl_path: str | Path | None = None) -> None:
        path = Path(ddl_path) if ddl_path else Path(__file__).resolve().parents[1] / "sql" / "schema_pg.sql"
        sql = path.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.execute(sql)
            conn.commit()

    def _emit_event_tx(
        self, conn: Any, run_id: str, event_type: str, data: dict[str, Any], item_id: str | None = None
    ) -> int:
        row = conn.execute(
            """INSERT INTO trace_events (run_id, item_id, event_type, data_json)
               VALUES (%s, %s, %s, %s::jsonb) RETURNING event_id""",
            (run_id, item_id, event_type, json.dumps(data, ensure_ascii=False)),
        ).fetchone()
        return int(row["event_id"])

    def create_run(self, req: CreateRunRequest) -> dict[str, Any]:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        with self._connect() as conn:
            with conn.transaction():
                conn.execute(
                    """INSERT INTO eval_runs (run_id, name, baseline_tag, candidate_tag, status, total_items)
                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    (run_id, req.name, req.baseline_tag, req.candidate_tag, RunStatus.PENDING.value, len(req.cases)),
                )
                for case in req.cases:
                    item_id = f"itm_{uuid.uuid4().hex[:12]}"
                    conn.execute(
                        """INSERT INTO eval_items (item_id, run_id, case_id, payload_json, status, max_attempts)
                           VALUES (%s, %s, %s, %s::jsonb, %s, %s)""",
                        (item_id, run_id, case.case_id, case.model_dump_json(), ItemStatus.PENDING.value, req.max_attempts),
                    )
                    payload = {"run_id": run_id, "item_id": item_id, "case_id": case.case_id}
                    conn.execute(
                        """INSERT INTO outbox_events (run_id, item_id, stream_name, payload_json)
                           VALUES (%s, %s, %s, %s::jsonb)""",
                        (run_id, item_id, self.stream_name, json.dumps(payload, ensure_ascii=False)),
                    )
                self._emit_event_tx(
                    conn,
                    run_id,
                    "run_created",
                    {"name": req.name, "total_items": len(req.cases), "candidate_tag": req.candidate_tag},
                )
        return self.get_run(run_id)  # type: ignore[return-value]

    def fetch_pending_outbox(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            with conn.transaction():
                rows = conn.execute(
                    """SELECT outbox_id, run_id, item_id, stream_name, payload_json, attempts
                       FROM outbox_events
                       WHERE status = 'pending' AND stream_name = %s
                       ORDER BY outbox_id ASC
                       LIMIT %s
                       FOR UPDATE SKIP LOCKED""",
                    (self.stream_name, limit),
                ).fetchall()
        return [
            {
                "outbox_id": r["outbox_id"],
                "run_id": r["run_id"],
                "item_id": r["item_id"],
                "stream_name": r["stream_name"],
                "payload": r["payload_json"],
                "attempts": r["attempts"],
            }
            for r in rows
        ]

    def mark_outbox_published(self, outbox_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """UPDATE outbox_events
                   SET status = 'published', attempts = attempts + 1, published_at = NOW()
                   WHERE outbox_id = %s""",
                (outbox_id,),
            )
            conn.commit()

    def is_terminal(self, item_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT status FROM eval_items WHERE item_id = %s", (item_id,)).fetchone()
            return row is not None and row["status"] in ("completed", "dead_letter")

    def claim_item(self, item_id: str, worker_id: str, lease_seconds: int = 30) -> dict[str, Any] | None:
        now = _utcnow()
        lease_until = now + timedelta(seconds=lease_seconds)
        with self._connect() as conn:
            with conn.transaction():
                row = conn.execute(
                    "SELECT * FROM eval_items WHERE item_id = %s FOR UPDATE", (item_id,)
                ).fetchone()
                if row is None or row["status"] in (ItemStatus.COMPLETED.value, ItemStatus.DEAD_LETTER.value):
                    return None
                if row["status"] == ItemStatus.CLAIMED.value and row["lease_until"] and row["lease_until"] > now:
                    return None
                new_version = row["version"] + 1
                new_attempts = row["attempt_count"] + 1
                cur = conn.execute(
                    """UPDATE eval_items
                       SET status = %s, version = %s, worker_id = %s, lease_until = %s,
                           attempt_count = %s, updated_at = NOW()
                       WHERE item_id = %s AND version = %s""",
                    (ItemStatus.CLAIMED.value, new_version, worker_id, lease_until, new_attempts, item_id, row["version"]),
                )
                if cur.rowcount != 1:
                    return None
                conn.execute(
                    "UPDATE eval_runs SET status = %s, updated_at = NOW() WHERE run_id = %s AND status = %s",
                    (RunStatus.RUNNING.value, row["run_id"], RunStatus.PENDING.value),
                )
                self._emit_event_tx(
                    conn,
                    row["run_id"],
                    "item_claimed",
                    {"case_id": row["case_id"], "worker_id": worker_id, "version": new_version, "attempt": new_attempts},
                    item_id=item_id,
                )
                return {
                    "item_id": item_id,
                    "run_id": row["run_id"],
                    "case_id": row["case_id"],
                    "case": EvalCase.model_validate(row["payload_json"]),
                    "version": new_version,
                    "attempt_count": new_attempts,
                    "max_attempts": row["max_attempts"],
                }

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
        idem_key = f"{run_id}:{item_id}:{step_index}:{step_name}"
        with self._connect() as conn:
            with conn.transaction():
                cur = conn.execute(
                    """INSERT INTO step_executions
                       (step_idempotency_key, run_id, item_id, step_name, step_index,
                        input_json, output_json, latency_ms, tokens, status, worker_id)
                       VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s)
                       ON CONFLICT (step_idempotency_key) DO NOTHING""",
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
                    ),
                )
                inserted = cur.rowcount == 1
                row = conn.execute(
                    "SELECT * FROM step_executions WHERE step_idempotency_key = %s", (idem_key,)
                ).fetchone()
                if inserted:
                    self._emit_event_tx(
                        conn,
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
        return inserted, {
            "step_idempotency_key": idem_key,
            "step_index": row["step_index"],
            "step_name": row["step_name"],
            "input_data": row["input_json"],
            "output_data": row["output_json"],
            "latency_ms": row["latency_ms"],
            "tokens": row["tokens"],
            "status": row["status"],
            "worker_id": row["worker_id"],
        }

    def complete_item_cas(
        self, *, item_id: str, expected_version: int, result_payload: dict[str, Any], passed: bool
    ) -> bool:
        with self._connect() as conn:
            with conn.transaction():
                cur = conn.execute(
                    """UPDATE eval_items
                       SET status = %s, version = version + 1, lease_until = NULL,
                           result_json = %s::jsonb, updated_at = NOW()
                       WHERE item_id = %s AND version = %s AND status = %s""",
                    (
                        ItemStatus.COMPLETED.value,
                        json.dumps(result_payload, ensure_ascii=False),
                        item_id,
                        expected_version,
                        ItemStatus.CLAIMED.value,
                    ),
                )
                if cur.rowcount != 1:
                    return False
                row = conn.execute("SELECT run_id, case_id FROM eval_items WHERE item_id = %s", (item_id,)).fetchone()
                self._emit_event_tx(
                    conn,
                    row["run_id"],
                    "item_done",
                    {
                        "case_id": row["case_id"],
                        "passed": passed,
                        "decision": result_payload.get("decision"),
                        "first_deviation_step": (result_payload.get("score") or {}).get("first_deviation_step"),
                    },
                    item_id=item_id,
                )
                self._refresh_run_tx(conn, row["run_id"])
                return True

    def dead_letter_item_cas(self, item_id: str, expected_version: int, error_message: str) -> bool:
        with self._connect() as conn:
            with conn.transaction():
                cur = conn.execute(
                    """UPDATE eval_items
                       SET status = %s, version = version + 1, lease_until = NULL,
                           error_message = %s, updated_at = NOW()
                       WHERE item_id = %s AND version = %s AND status = %s""",
                    (ItemStatus.DEAD_LETTER.value, error_message, item_id, expected_version, ItemStatus.CLAIMED.value),
                )
                if cur.rowcount != 1:
                    return False
                row = conn.execute("SELECT run_id, case_id FROM eval_items WHERE item_id = %s", (item_id,)).fetchone()
                self._emit_event_tx(conn, row["run_id"], "item_dlq", {"case_id": row["case_id"], "error": error_message}, item_id=item_id)
                self._refresh_run_tx(conn, row["run_id"])
                return True

    def _refresh_run_tx(self, conn: Any, run_id: str) -> None:
        conn.execute("SELECT run_id FROM eval_runs WHERE run_id = %s FOR UPDATE", (run_id,))
        items = conn.execute("SELECT status, result_json FROM eval_items WHERE run_id = %s", (run_id,)).fetchall()
        total = len(items)
        completed = [r for r in items if r["status"] == ItemStatus.COMPLETED.value]
        dlq = [r for r in items if r["status"] == ItemStatus.DEAD_LETTER.value]
        done = len(completed) + len(dlq)
        scores = [r["result_json"]["score"] for r in completed if r["result_json"]]
        passed = sum(1 for s in scores if s.get("passed"))
        summary: dict[str, Any] | None = None
        new_status = RunStatus.RUNNING.value
        if done >= total:
            new_status = RunStatus.COMPLETED.value if not dlq else RunStatus.FAILED.value
            n = len(scores) or 1
            deviations: dict[str, int] = {}
            for s in scores:
                st = s.get("first_deviation_step")
                if st:
                    deviations[st] = deviations.get(st, 0) + 1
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
            """UPDATE eval_runs SET status = %s, done_items = %s, passed_items = %s,
               summary_json = %s::jsonb, updated_at = NOW() WHERE run_id = %s""",
            (new_status, done, passed, json.dumps(summary, ensure_ascii=False) if summary else None, run_id),
        )
        if summary is not None:
            self._emit_event_tx(conn, run_id, "run_completed", summary)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM eval_runs WHERE run_id = %s", (run_id,)).fetchone()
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
            "summary": row["summary_json"],
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat(),
        }

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT run_id FROM eval_runs ORDER BY created_at DESC LIMIT %s", (limit,)).fetchall()
        return [self.get_run(r["run_id"]) for r in rows]  # type: ignore[misc]

    def get_replay(self, run_id: str) -> dict[str, Any] | None:
        run = self.get_run(run_id)
        if run is None:
            return None
        with self._connect() as conn:
            items = conn.execute("SELECT * FROM eval_items WHERE run_id = %s ORDER BY case_id ASC", (run_id,)).fetchall()
            steps = conn.execute(
                "SELECT * FROM step_executions WHERE run_id = %s ORDER BY item_id, step_index", (run_id,)
            ).fetchall()
        steps_by_item: dict[str, list[dict[str, Any]]] = {}
        for s in steps:
            steps_by_item.setdefault(s["item_id"], []).append(
                {
                    "step_idempotency_key": s["step_idempotency_key"],
                    "step_index": s["step_index"],
                    "step_name": s["step_name"],
                    "input_data": s["input_json"],
                    "output_data": s["output_json"],
                    "latency_ms": s["latency_ms"],
                    "tokens": s["tokens"],
                    "status": s["status"],
                    "worker_id": s["worker_id"],
                }
            )
        return {
            "run": run,
            "items": [
                {
                    "item_id": r["item_id"],
                    "run_id": r["run_id"],
                    "case_id": r["case_id"],
                    "case": r["payload_json"],
                    "status": r["status"],
                    "version": r["version"],
                    "worker_id": r["worker_id"],
                    "attempt_count": r["attempt_count"],
                    "max_attempts": r["max_attempts"],
                    "result": r["result_json"],
                    "error_message": r["error_message"],
                    "steps": steps_by_item.get(r["item_id"], []),
                }
                for r in items
            ],
        }

    def get_events_after(self, run_id: str, last_event_id: int = 0, limit: int = 500) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT event_id, run_id, item_id, event_type, data_json, created_at
                   FROM trace_events WHERE run_id = %s AND event_id > %s
                   ORDER BY event_id ASC LIMIT %s""",
                (run_id, last_event_id, limit),
            ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "run_id": r["run_id"],
                "item_id": r["item_id"],
                "event_type": r["event_type"],
                "data": r["data_json"],
                "created_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]
