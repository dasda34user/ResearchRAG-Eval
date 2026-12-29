-- PostgreSQL 16 schema for AgentEval
-- Covers: eval runs, per-case items (with optimistic lock version),
-- transactional outbox, step-level idempotency results, and monotonic trace events.

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id          TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    baseline_tag    TEXT NOT NULL DEFAULT 'v1',
    candidate_tag   TEXT NOT NULL DEFAULT 'v2',
    status          TEXT NOT NULL,          -- pending | running | completed | failed
    total_items     INTEGER NOT NULL,
    done_items      INTEGER NOT NULL DEFAULT 0,
    passed_items    INTEGER NOT NULL DEFAULT 0,
    summary_json    JSONB,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS eval_items (
    item_id         TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    case_id         TEXT NOT NULL,
    payload_json    JSONB NOT NULL,
    status          TEXT NOT NULL,          -- pending | claimed | completed | dead_letter
    version         INTEGER NOT NULL DEFAULT 0,
    worker_id       TEXT,
    lease_until     TIMESTAMPTZ,
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    max_attempts    INTEGER NOT NULL DEFAULT 3,
    result_json     JSONB,
    error_message   TEXT,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (run_id, case_id)
);
CREATE INDEX IF NOT EXISTS idx_eval_items_run_status ON eval_items (run_id, status);
CREATE INDEX IF NOT EXISTS idx_eval_items_lease ON eval_items (status, lease_until);

CREATE TABLE IF NOT EXISTS outbox_events (
    outbox_id       BIGSERIAL PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    item_id         TEXT NOT NULL REFERENCES eval_items(item_id) ON DELETE CASCADE,
    stream_name     TEXT NOT NULL,
    payload_json    JSONB NOT NULL,
    status          TEXT NOT NULL DEFAULT 'pending',  -- pending | published
    attempts        INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    published_at    TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_outbox_pending ON outbox_events (status, outbox_id);

CREATE TABLE IF NOT EXISTS step_executions (
    step_idempotency_key TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    item_id         TEXT NOT NULL REFERENCES eval_items(item_id) ON DELETE CASCADE,
    step_name       TEXT NOT NULL,
    step_index      INTEGER NOT NULL,
    input_json      JSONB NOT NULL,
    output_json     JSONB NOT NULL,
    latency_ms      DOUBLE PRECISION NOT NULL DEFAULT 0,
    tokens          INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL,          -- ok | error | skipped
    worker_id       TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_step_exec_item ON step_executions (item_id, step_index);

CREATE TABLE IF NOT EXISTS trace_events (
    event_id        BIGSERIAL PRIMARY KEY,
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    item_id         TEXT,
    event_type      TEXT NOT NULL,          -- run_started | item_claimed | step_done | item_done | item_dlq | run_completed
    data_json       JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_trace_events_run_cursor ON trace_events (run_id, event_id);
