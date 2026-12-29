"""OutboxRelay and EvalWorker with lease recovery, idempotency, CAS, and fault injection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .models import AgentExecution, EvalCase
from .scoring import score_item


RunnerFn = Callable[[EvalCase], AgentExecution]


class WorkerCrashError(RuntimeError):
    """Raised intentionally by FaultConfig to simulate SIGKILL mid-execution."""


@dataclass
class FaultConfig:
    """Configurable fault injection hooks for deterministic chaos drills."""

    crash_item_ids_once: set[str] | None = None
    crash_after_step_index: int = 1
    drop_ack_item_ids_once: set[str] | None = None
    duplicate_publish_count: int = 0
    _crashed: set[str] | None = None
    _ack_dropped: set[str] | None = None

    def should_crash(self, item_id: str, step_index: int) -> bool:
        if not self.crash_item_ids_once or item_id not in self.crash_item_ids_once:
            return False
        if self._crashed is None:
            self._crashed = set()
        if item_id in self._crashed:
            return False
        if step_index >= self.crash_after_step_index:
            self._crashed.add(item_id)
            return True
        return False

    def should_drop_ack(self, item_id: str) -> bool:
        if not self.drop_ack_item_ids_once or item_id not in self.drop_ack_item_ids_once:
            return False
        if self._ack_dropped is None:
            self._ack_dropped = set()
        if item_id in self._ack_dropped:
            return False
        self._ack_dropped.add(item_id)
        return True


class OutboxRelay:
    """Polls transactional outbox_events and publishes reliably to the stream broker."""

    def __init__(self, store: Any, broker: Any, fault: FaultConfig | None = None) -> None:
        self.store = store
        self.broker = broker
        self.fault = fault

    def relay_once(self, batch_size: int = 50) -> int:
        pending = self.store.fetch_pending_outbox(limit=batch_size)
        published = 0
        extra = self.fault.duplicate_publish_count if self.fault else 0
        for row in pending:
            copies = 1 + extra
            for _ in range(copies):
                self.broker.xadd(row["stream_name"], row["payload"])
            self.store.mark_outbox_published(row["outbox_id"])
            published += 1
        return published


class EvalWorker:
    """Consumes eval jobs with optimistic version fencing, step idempotency, and DLQ."""

    def __init__(
        self,
        *,
        worker_id: str,
        store: Any,
        broker: Any,
        runner: RunnerFn,
        stream_name: str = "agenteval:jobs",
        group_name: str = "agenteval-workers",
        lease_seconds: int = 30,
        fault: FaultConfig | None = None,
    ) -> None:
        self.worker_id = worker_id
        self.store = store
        self.broker = broker
        self.runner = runner
        self.stream_name = stream_name
        self.group_name = group_name
        self.lease_seconds = lease_seconds
        self.fault = fault
        self.broker.ensure_group(self.stream_name, self.group_name)
        self.stats = {
            "processed": 0,
            "dedup_skipped": 0,
            "cas_rejected": 0,
            "crashed": 0,
            "ack_dropped": 0,
            "dlq": 0,
            "steps_inserted": 0,
            "steps_reused": 0,
        }

    def process_message(self, msg: Any) -> str:
        item_id = msg.payload["item_id"]
        claimed = self.store.claim_item(item_id, self.worker_id, lease_seconds=self.lease_seconds)
        if claimed is None:
            # Keep pending messages recoverable while the owner holds a live lease.
            if not self.store.is_terminal(item_id):
                return "leased"
            self.stats["dedup_skipped"] += 1
            self.broker.xack(self.stream_name, self.group_name, msg.message_id)
            return "skipped"

        case: EvalCase = claimed["case"]
        run_id: str = claimed["run_id"]
        version: int = claimed["version"]
        attempt: int = claimed["attempt_count"]
        max_attempts: int = claimed["max_attempts"]

        try:
            exec_res = self.runner(case)
            for step in exec_res.steps:
                inserted, _ = self.store.record_step_idempotent(
                    run_id=run_id,
                    item_id=item_id,
                    case_id=case.case_id,
                    step_index=step.step_index,
                    step_name=step.step_name,
                    input_data=step.input_data,
                    output_data=step.output_data,
                    latency_ms=step.latency_ms,
                    tokens=step.tokens,
                    status=step.status,
                    worker_id=self.worker_id,
                )
                if inserted:
                    self.stats["steps_inserted"] += 1
                else:
                    self.stats["steps_reused"] += 1

                if self.fault and self.fault.should_crash(item_id, step.step_index):
                    self.stats["crashed"] += 1
                    raise WorkerCrashError(
                        f"Simulated worker crash on {item_id} after step {step.step_index}"
                    )

            score = score_item(case, exec_res)
            result_payload = {
                "item_id": item_id,
                "case_id": case.case_id,
                "question": case.question,
                "decision": exec_res.decision,
                "answer_text": exec_res.answer_text,
                "actual_route": exec_res.actual_route,
                "tool_calls": exec_res.tool_calls,
                "retrieved_docs": exec_res.retrieved_docs,
                "retrieved_pages": exec_res.retrieved_pages,
                "score": score.model_dump(),
                "attempt_count": attempt,
                "worker_id": self.worker_id,
            }

            committed = self.store.complete_item_cas(
                item_id=item_id,
                expected_version=version,
                result_payload=result_payload,
                passed=score.passed,
            )
            if not committed:
                self.stats["cas_rejected"] += 1
                if not self.store.is_terminal(item_id):
                    return "cas_rejected"
                self.broker.xack(self.stream_name, self.group_name, msg.message_id)
                return "cas_rejected"

            self.stats["processed"] += 1
            if self.fault and self.fault.should_drop_ack(item_id):
                # Commit succeeded in DB, but ACK was lost on the wire!
                self.stats["ack_dropped"] += 1
                return "ack_dropped"

            self.broker.xack(self.stream_name, self.group_name, msg.message_id)
            return "completed"

        except WorkerCrashError:
            # Leave message unacked in PEL and leave DB row claimed until lease expiry.
            if attempt >= max_attempts:
                if not self.store.dead_letter_item_cas(item_id, version, "max attempts exceeded after crash"):
                    return "cas_rejected"
                self.broker.send_to_dlq(self.stream_name, msg.payload, "max_attempts_exceeded")
                self.broker.xack(self.stream_name, self.group_name, msg.message_id)
                self.stats["dlq"] += 1
                return "dlq"
            return "crashed"

        except Exception as exc:
            if attempt >= max_attempts:
                if not self.store.dead_letter_item_cas(item_id, version, f"{type(exc).__name__}: {exc}"):
                    return "cas_rejected"
                self.broker.send_to_dlq(self.stream_name, msg.payload, str(exc))
                self.broker.xack(self.stream_name, self.group_name, msg.message_id)
                self.stats["dlq"] += 1
                return "dlq"
            return "retryable_error"

    def run_once(self, count: int = 10) -> list[str]:
        msgs = self.broker.xreadgroup(self.stream_name, self.group_name, self.worker_id, count=count)
        return [self.process_message(m) for m in msgs]

    def reclaim_and_run(self, min_idle_seconds: float = 0.0, count: int = 10) -> list[str]:
        msgs = self.broker.xautoclaim(
            self.stream_name, self.group_name, self.worker_id, min_idle_seconds=min_idle_seconds, count=count
        )
        return [self.process_message(m) for m in msgs]
