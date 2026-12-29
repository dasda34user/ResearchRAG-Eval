"""Contract tests for the remote Streamable HTTP MCP gateway (auth, rate limit, allowlist, tracing)."""

from __future__ import annotations

from agenteval.mcp_http import MCPHttpService


def _svc(rpm: int = 60) -> MCPHttpService:
    return MCPHttpService(api_token="test-secret-token", rate_limit_per_min=rpm)


def test_mcp_http_rejects_missing_and_invalid_bearer():
    svc = _svc()
    code, _, body = svc.handle_rpc(
        auth_header=None, traceparent_header=None, body={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    )
    assert code == 401
    assert body["error"]["code"] == -32001

    code2, _, _ = svc.handle_rpc(
        auth_header="Bearer wrong-token",
        traceparent_header=None,
        body={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    )
    assert code2 == 401


def test_mcp_http_allowlist_and_traceparent_propagation():
    svc = _svc()
    tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    code, hdrs, body = svc.handle_rpc(
        auth_header="Bearer test-secret-token",
        traceparent_header=tp,
        body={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "search_papers", "arguments": {"query": "OpenBMI"}}},
    )
    assert code == 200
    assert hdrs["X-Trace-Id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert hdrs["traceparent"] == tp
    assert body["result"]["structuredContent"]["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"


def test_mcp_http_blocks_write_tool_and_path_traversal():
    svc = _svc()
    code_forbid, _, body = svc.handle_rpc(
        auth_header="Bearer test-secret-token",
        traceparent_header=None,
        body={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "delete_paper", "arguments": {"doc_id": "x"}}},
    )
    assert code_forbid == 403
    assert "not allowed" in body["error"]["message"]

    code_trav, _, _ = svc.handle_rpc(
        auth_header="Bearer test-secret-token",
        traceparent_header=None,
        body={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "read_passages", "arguments": {"path": "../../etc/passwd"}}},
    )
    assert code_trav == 400


def test_mcp_http_rate_limit_returns_429_with_retry_after():
    svc = _svc(rpm=2)
    req = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    assert svc.handle_rpc(auth_header="Bearer test-secret-token", traceparent_header=None, body=req)[0] == 200
    assert svc.handle_rpc(auth_header="Bearer test-secret-token", traceparent_header=None, body=req)[0] == 200
    code, hdrs, _ = svc.handle_rpc(auth_header="Bearer test-secret-token", traceparent_header=None, body=req)
    assert code == 429
    assert int(hdrs["Retry-After"]) >= 1
