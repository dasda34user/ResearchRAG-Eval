import asyncio
from fastmcp import Client
from hosted import mcp


async def check():
    async with Client(mcp) as client:
        print([t.name for t in await client.list_tools()])
        args = dict(
            expected_route="lexical",
            actual_route="lexical",
            expected_doc="doc1",
            expected_page=3,
            evidence=[["doc1", 2], ["doc2", 3]],
        )
        assert not (await client.call_tool("evaluate_trace", args)).data["passed"]
        args["evidence"] = [["doc1", 3]]
        assert (await client.call_tool("evaluate_trace", args)).data["passed"]
        papers = (
            await client.call_tool("find_papers", {"query": "OpenBMI", "limit": 3})
        ).data["papers"]
        assert papers
        print("records", len(papers))
        med = next(p for p in papers if p["source"] == "MED")
        assert (await client.call_tool("read_evidence", {"pmid": med["id"]})).data[
            "paper"
        ]
        print(
            (
                await client.call_tool(
                    "ask_researchrag",
                    dict(
                        question="What EEG paradigms are studied?", keywords="OpenBMI"
                    ),
                )
            ).data["decision"]
        )
        assert (await client.call_tool("evaluation_examples", {})).data["summary"][
            "total"
        ] == 3


if __name__ == "__main__":
    asyncio.run(check())
