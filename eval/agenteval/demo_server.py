"""Zero-dependency local demo server (stdlib ThreadingHTTPServer + SSE + replay UI)."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .broker import InMemoryStreamBroker
from .engine import EvalWorker, OutboxRelay
from .models import CreateRunRequest
from .runner import build_sample_cases, sample_agent_runner
from .store import SqliteStore

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
DB_PATH = Path(__file__).resolve().parents[1] / "agenteval_demo.db"

STORE = SqliteStore(DB_PATH)
BROKER = InMemoryStreamBroker()
RELAY = OutboxRelay(STORE, BROKER)
WORKER = EvalWorker(worker_id="demo-worker-1", store=STORE, broker=BROKER, runner=sample_agent_runner)


def _bg_loop() -> None:
    while True:
        RELAY.relay_once(batch_size=20)
        WORKER.run_once(count=1)
        time.sleep(0.18)


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            html = STATIC_INDEX.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/sample-cases":
            self._send_json(200, [c.model_dump() for c in build_sample_cases()])
            return

        if path == "/api/runs":
            self._send_json(200, STORE.list_runs(limit=30))
            return

        if path.startswith("/api/runs/") and path.endswith("/replay"):
            run_id = path.split("/")[3]
            data = STORE.get_replay(run_id)
            self._send_json(200 if data else 404, data or {"detail": "run not found"})
            return

        if path.startswith("/api/runs/") and path.endswith("/stream"):
            run_id = path.split("/")[3]
            if STORE.get_run(run_id) is None:
                self._send_json(404, {"detail": "run not found"})
                return
            qs = parse_qs(parsed.query)
            hdr = self.headers.get("Last-Event-ID")
            cursor = int(hdr) if hdr and hdr.isdigit() else int(qs.get("last_event_id", ["0"])[0])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            cur = cursor
            idle = 0
            try:
                while idle < 80:
                    events = STORE.get_events_after(run_id, last_event_id=cur, limit=100)
                    if events:
                        idle = 0
                        for ev in events:
                            cur = ev["event_id"]
                            chunk = (
                                f"id: {cur}\n"
                                f"event: {ev['event_type']}\n"
                                f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                            )
                            self.wfile.write(chunk.encode("utf-8"))
                            self.wfile.flush()
                            if ev["event_type"] == "run_completed":
                                return
                    else:
                        idle += 1
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        time.sleep(0.25)
            except (BrokenPipeError, ConnectionResetError):
                return
            return

        if path.startswith("/api/runs/"):
            run_id = path.split("/")[3]
            data = STORE.get_run(run_id)
            self._send_json(200 if data else 404, data or {"detail": "run not found"})
            return

        self._send_json(404, {"detail": "not found"})

    def do_POST(self) -> None:
        if self.path == "/api/runs":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            req = CreateRunRequest.model_validate(body)
            run = STORE.create_run(req)
            self._send_json(201, run)
            return
        self._send_json(404, {"detail": "not found"})

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


def main() -> None:
    threading.Thread(target=_bg_loop, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 8788), Handler)
    print("AgentEval demo UI ready at http://127.0.0.1:8788 (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")


if __name__ == "__main__":
    main()
