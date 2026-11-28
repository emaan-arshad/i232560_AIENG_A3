"""PART B (items 8-9): the same tools exposed with the official MCP Python SDK (FastMCP).
Compare with the raw server: the SDK handles initialize / tools/list / tools/call for us and
builds the JSON Schema from the type hints + docstrings. The tool LOGIC lives in tools.py."""
from mcp.server.fastmcp import FastMCP
import tools

mcp = FastMCP("wandering-kettle")


@mcp.tool()
def search_cafe_docs(query: str, top_k: int = 3, topic: str | None = None) -> str:
    """Semantic search over The Wandering Kettle's documents. Returns the top_k most relevant
    passages with source file, section and similarity score. Optional `topic` restricts the search
    to one document (see list_topics)."""
    return tools.search_cafe_docs(query, top_k, topic)


@mcp.tool()
def list_topics() -> str:
    """List the available document topics (one per source file) with their section headings."""
    return tools.list_topics()


@mcp.tool()
def get_document(topic: str) -> str:
    """Return the full text of one document by topic name (e.g. 'faqs', 'menu', 'allergies')."""
    return tools.get_document(topic)

if __name__ == "__main__":
    from rag import get_store
    get_store("chunked")   # build the index BEFORE serving, like the raw server does
    mcp.run()              # stdio transport
