"""Live, isolated PG + Redis regression. Run with a dedicated DB and Redis namespace."""

import json, time, os, sys, uuid, statistics
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from agenteval import CreateRunRequest, EvalCase, ExpectedTrace, EvalWorker, OutboxRelay
from agenteval.pg_store import PostgresStore
from agenteval.redis_broker import RedisStreamBroker
from agenteval.researchrag_runner import run_researchrag_case


def run(rows, mode, workers):
    stream = "bench:" + uuid.uuid4().hex
    store = PostgresStore(os.environ["PG_DSN"], stream)
    store.init_schema()
    broker = RedisStreamBroker(os.environ["REDIS_URL"], stream + ":dlq")
    cases = [
        EvalCase(
            case_id=r["id"],
            question=r["user"],
            metadata={"retriever": mode},
            expected=ExpectedTrace(
                evidence_slots=[(s["doc"], s["pages"]) for s in r["slots"]],
                max_tool_calls=16,
                should_abstain=not r["answerable"],
            ),
        )
        for r in rows
    ]
    from fastapi.testclient import TestClient

    os.environ["DATABASE_URL"] = os.environ["PG_DSN"]
    from agenteval import api

    api.store = store
    client = TestClient(api.app)
    response = client.post(
        "/api/runs", json=CreateRunRequest(name=stream, cases=cases).model_dump()
    )
    response.raise_for_status()
    rid = response.json()["run_id"]
    print("run", rid, flush=True)
    relay = OutboxRelay(store, broker)
    while relay.relay_once():
        pass

    def task(i):
        w = EvalWorker(
            worker_id=str(i),
            store=store,
            broker=broker,
            runner=run_researchrag_case,
            stream_name=stream,
            lease_seconds=150,
        )
        result = w.run_once(count=1)
        if result != ["completed"]:
            errors = [
                x["error_message"]
                for x in store.get_replay(rid)["items"]
                if x["error_message"]
            ]
            raise RuntimeError((result, errors[:1]))

    start = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(task, range(len(rows))), 1):
            if i % 10 == 0:
                print(i, flush=True)
    replay = client.get(f"/api/runs/{rid}/replay").json()
    assert replay["run"]["status"] == "completed"
    url = f"/api/runs/{rid}/stream"

    def ids(headers):
        return [
            int(line[4:])
            for line in client.get(url, headers=headers).text.splitlines()
            if line.startswith("id: ")
        ]

    events = ids({})
    assert (
        events == sorted(set(events))
        and ids({"Last-Event-ID": str(events[1])}) == events[2:]
    )
    report(store, broker, rid, stream, rows, workers, mode, start)


def report(store, broker, rid, stream, rows, workers, mode, start):
    items = store.get_replay(rid)["items"]
    assert len(items) == len(rows) and all(i["status"] == "completed" for i in items)
    labels = {r["id"]: r for r in rows}
    hits = abstain = 0
    routes = {}
    times = []
    for x in items:
        r = labels[x["case_id"]]
        evidence = x["steps"][2]["output_data"]["evidence"]
        result = x["result"]
        route = result["actual_route"]
        routes[route] = routes.get(route, 0) + 1
        times.append(result["score"]["total_latency_ms"])
        if r["answerable"]:
            hits += bool(r["slots"]) and all(
                any(
                    str(doc).startswith(slot["doc"]) and page in slot["pages"]
                    for doc, page in evidence
                )
                for slot in r["slots"]
            )
        else:
            abstain += result["decision"] == "abstain"
    assert not broker.client.xpending(stream, "agenteval-workers")["pending"]
    print(
        json.dumps(
            dict(
                run=rid,
                n=len(rows),
                workers=workers,
                mode=mode,
                seconds=round(time.monotonic() - start, 2) if start else None,
                page_hits=hits,
                abstain=abstain,
                routes=routes,
                median_ms=statistics.median(times),
                pending=broker.client.xpending(stream, "agenteval-workers")["pending"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))["cases"]
    run(data[: int(sys.argv[2])], sys.argv[3], int(sys.argv[4]))
