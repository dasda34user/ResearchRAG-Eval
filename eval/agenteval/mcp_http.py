"""Remote Streamable HTTP MCP gateway wrapper (P1 security & observability upgrade).

Upgrades local stdio MCP to a container-ready HTTP JSON-RPC 2.0 endpoint with:
- Constant-time Bearer token authentication (401 on missing/invalid token)
- Per-token sliding-window rate limiting (429 + Retry-After)
- Strict read-only tool allowlist & path-traversal rejection (403 / 400)
- W3C `traceparent` header extraction & response propagation for end-to-end OTel tracing

Runs zero-dependency via stdlib `ThreadingHTTPServer`:
    MCP_API_TOKEN=secret python -m agenteval.mcp_http
"""

from __future__ import annotations

import hmac
import json
import os
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

ALLOWLISTED_READONLY_TOOLS: dict[str, str] = {
    "search_papers": "Lexical FTS5/BM25 search across read-only corpus metadata and chunks.",
    "search_deep": "Expanded read-only candidate search with work/page deduplication.",
    "read_evidence": "Read structured table/text evidence at page-level coordinates.",
    "plan_search_queries": "Generate normalized bilingual keyword queries (read-only).",
    "find_papers": "Disambiguate papers by title/author/year in the read-only catalog.",
    "read_passages": "Read bounded text passages by chunk/doc ID (read-only).",
    "compare_papers": "Compare verified evidence slots across multiple papers (read-only).",
}

_TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
_BAD_PATH_RE = re.compile(r"(?:\.\./|\.\.\\|^[a-zA-Z]:\\|^/etc/|^/proc/)")


class RateLimiter:
    """Thread-safe per-token sliding-window limiter."""

    def __init__(self, limit_per_minute: int = 60) -> None:
        self.limit = max(1, limit_per_minute)
        self._window = 60.0
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and (now - q[0]) >= self._window:
                q.popleft()
            if len(q) >= self.limit:
                retry_after = max(1, int(self._window - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


def parse_traceparent(header_value: str | None) -> dict[str, str] | None:
    if not header_value:
        return None
    m = _TRACEPARENT_RE.match(header_value.strip().lower())
    if not m:
        return None
    return {"trace_id": m.group(1), "parent_span_id": m.group(2), "flags": m.group(3), "raw": header_value.strip()}


def _has_unsafe_path(obj: Any) -> bool:
    if isinstance(obj, str):
        return bool(_BAD_PATH_RE.search(obj))
    if isinstance(obj, dict):
        return any(_has_unsafe_path(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_unsafe_path(v) for v in obj)
    return False


ToolDispatcher = Callable[[str, dict[str, Any], dict[str, str] | None], dict[str, Any]]


def _default_dispatcher(tool_name: str, args: dict[str, Any], trace_ctx: dict[str, str] | None) -> dict[str, Any]:
    """Safe read-only stub dispatcher used in standalone demo/CI mode."""
    return {
        "mode": "readonly_stub",
        "tool": tool_name,
        "received_args": args,
        "trace_id": trace_ctx["trace_id"] if trace_ctx else None,
        "hits": [],
    }


class MCPHttpService:
    """Pure protocol/security handler testable directly without binding a socket."""

    def __init__(
        self,
        *,
        api_token: str,
        rate_limit_per_min: int = 60,
        dispatcher: ToolDispatcher | None = None,
    ) -> None:
        self.api_token = api_token
        self.limiter = RateLimiter(rate_limit_per_min)
        self.dispatcher = dispatcher or _default_dispatcher

    def handle_rpc(
        self,
        *,
        auth_header: str | None,
        traceparent_header: str | None,
        body: dict[str, Any],
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        # 1. Bearer authentication (constant-time)
        token = ""
        if auth_header and auth_header.startswith("Bearer "):
            token = auth_header[len("Bearer ") :].strip()
        if not self.api_token or not hmac.compare_digest(token, self.api_token):
            return 401, {}, {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32001, "message": "Unauthorized"}}

        # 2. Sliding-window rate limit
        allowed, retry_after = self.limiter.allow(token)
        if not allowed:
            return (
                429,
                {"Retry-After": str(retry_after)},
                {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32002, "message": "Rate limit exceeded"}},
            )

        # 3. W3C traceparent propagation
        trace_ctx = parse_traceparent(traceparent_header)
        headers: dict[str, str] = {}
        if trace_ctx:
            headers["traceparent"] = trace_ctx["raw"]
            headers["X-Trace-Id"] = trace_ctx["trace_id"]

        method = body.get("method")
        req_id = body.get("id")
        params = body.get("params") or {}

        if method == "initialize":
            return (
                200,
                headers,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "capabilities": {"tools": {"readonly": True}},
                        "serverInfo": {"name": "ResearchRAG-MCP-HTTP", "version": "1.0.0"},
                    },
                },
            )

        if method == "tools/list":
            tools = [
                {"name": name, "description": desc, "annotations": {"readOnlyHint": True}}
                for name, desc in ALLOWLISTED_READONLY_TOOLS.items()
            ]
            return 200, headers, {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}

        if method == "tools/call":
            tool_name = params.get("name", "")
            args = params.get("arguments") or {}
            # 4. Strict read-only allowlist
            if tool_name not in ALLOWLISTED_READONLY_TOOLS:
                return (
                    403,
                    headers,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32003, "message": f"Tool not allowed: {tool_name}"},
                    },
                )
            # 5. Path-traversal guard
            if _has_unsafe_path(args):
                return (
                    400,
                    headers,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Unsafe path detected in tool arguments"},
                    },
                )
            content = self.dispatcher(tool_name, args, trace_ctx)
            return (
                200,
                headers,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"structuredContent": content, "isError": False},
                },
            )

        return (
            400,
            headers,
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}},
        )


def serve(host: str = "0.0.0.0", port: int = 8090) -> None:
    token = os.getenv("MCP_API_TOKEN", "")
    if not token:
        raise SystemExit("MCP_API_TOKEN environment variable is required")
    rpm = int(os.getenv("MCP_RATE_LIMIT_PER_MIN", "60"))
    svc = MCPHttpService(api_token=token, rate_limit_per_min=rpm)

    class Handler(BaseHTTPRequestHandler):
        def _write(self, code: int, extra_headers: dict[str, str], payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in extra_headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._write(200, {}, {"status": "ok", "mode": "readonly_http"})
                return
            self._write(404, {}, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path != "/mcp":
                self._write(404, {}, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception:
                self._write(400, {}, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid JSON"}})
                return
            code, hdrs, resp = svc.handle_rpc(
                auth_header=self.headers.get("Authorization"),
                traceparent_header=self.headers.get("traceparent"),
                body=body,
            )
            self._write(code, hdrs, resp)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"ResearchRAG MCP HTTP gateway listening on http://{host}:{port}/mcp (read-only)")
    server.serve_forever()


if __name__ == "__main__":
    serve(port=int(os.getenv("MCP_PORT", "8090")))
