"""PART B items 6-7, 10: watch the raw JSON-RPC wire traffic (initialize, tools/list, tools/call)."""
from mcp_client import RawStdioClient

print("### Handshake (initialize request/response + initialized notification)")
c = RawStdioClient(verbose=True)
print("\n### tools/list")
tools = c.list_tools()
print("tools:", [t["name"] for t in tools])
print("\n### tools/call")
text, err = c.call_tool(
    "search_cafe_docs",
    {"query": "How much does a Kettle Brew cost when ordered for two people?", "top_k": 2},
)
print("\nisError =", err)
print("\n### error handling: unknown tool -> JSON-RPC error; bad topic -> isError=true")
try:
    c.call_tool("does_not_exist", {})
except Exception as e:
    print("raised:", e)
print(c.call_tool("get_document", {"topic": "nope"}))
c.close()
