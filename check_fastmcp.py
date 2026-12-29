import sys, os, asyncio
from pathlib import Path
from fastmcp import Client
from fastmcp.client.transports import StdioTransport


async def main():
    env = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("RAG_", "RESEARCHRAG_", "PYTHONUTF8"))
    }
    transport = StdioTransport(
        sys.executable,
        ["-B", str(Path(__file__).resolve().with_name("serve_fastmcp.py"))],
        env=env,
    )
    if "--codex" in sys.argv:
        import tomllib

        config = tomllib.loads(
            (Path.home() / ".codex/config.toml").read_text(encoding="utf8")
        )["mcp_servers"]["researchrag"]
        if "url" in config:
            from fastmcp.client.transports import StreamableHttpTransport

            transport = StreamableHttpTransport(
                config["url"], auth=os.environ[config["bearer_token_env_var"]]
            )
        else:
            transport = StdioTransport(
                config["command"], config["args"], env=config.get("env", {})
            )
    async with Client(transport, timeout=160) as client:
        tools = {t.name for t in await client.list_tools()}
        print(sorted(tools), flush=True)
        assert len(tools) == 8
        paper = await client.call_tool("find_papers", {"query": "OpenBMI", "limit": 1})
        assert "OpenBMI" in str(paper.content)
        for question, expected in [
            ("OpenBMI 的采样率是多少？", "supported"),
            ("Z9K 模型在运动想象任务上的脑电去噪信噪比是多少？", "abstain"),
        ]:
            result = await client.call_tool("ask_researchrag", {"question": question})
            print(str(result.data)[:350], flush=True)
            assert result.data["decision"] == expected
            if expected == "supported":
                assert any(p == 3 for _, p in result.data["evidence"])
            else:
                assert result.data["answer"] is None


if __name__ == "__main__":
    asyncio.run(main())
