"""Authenticated loopback-only Streamable HTTP adapter, independent of stdio."""

import os
import secrets
import uvicorn
from starlette.responses import PlainTextResponse

TOKEN = os.environ.pop("RR_MCP_TOKEN", "")
if len(TOKEN) < 32:
    raise RuntimeError("RR_MCP_TOKEN must be configured")

from serve_fastmcp import app

transport = app.http_app(path="/mcp", transport="streamable-http", stateless_http=True)


async def local_only(scope, receive, send):
    if scope["type"] == "http":
        headers = dict(scope["headers"])
        if headers.get(b"host") != b"127.0.0.1:18763" or b"origin" in headers:
            return await PlainTextResponse("Forbidden", 403)(scope, receive, send)
        if not secrets.compare_digest(
            headers.get(b"authorization", b""), ("Bearer " + TOKEN).encode()
        ):
            return await PlainTextResponse(
                "Unauthorized", 401, headers={"WWW-Authenticate": "Bearer"}
            )(scope, receive, send)
    await transport(scope, receive, send)


if __name__ == "__main__":
    uvicorn.run(
        local_only, host="127.0.0.1", port=18763, proxy_headers=False, access_log=False
    )
