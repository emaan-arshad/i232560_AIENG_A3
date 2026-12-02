"""PART B items 8-10: MCP *client* (official SDK) launching the MCP *server* (part_b_mcp_sdk_server.py)
over stdio and tracing one tool call end to end."""
import asyncio
import json
import sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).parent


async def main():
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(ROOT / "part_b_mcp_sdk_server.py")],
        cwd=str(ROOT),
    )
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()                       # initialize handshake
            print("SERVER:", init.serverInfo.name, "| protocol", init.protocolVersion)
            tools = (await session.list_tools()).tools              # tools/list
            for t in tools:
                print(f"TOOL: {t.name}\n   schema: {json.dumps(t.inputSchema)}")
            args = {
                "query": "How much does a Kettle Brew cost when ordered for two people?",
                "top_k": 2,
            }
            print("\nCLIENT -> tools/call search_cafe_docs", args)
            res = await session.call_tool("search_cafe_docs", args)  # tools/call
            print("SERVER -> isError =", res.isError)
            print(res.content[0].text)


asyncio.run(main())
