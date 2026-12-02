# Demonstration checklist

Use a configured real LLM for answer-quality demonstrations. The mock provider is
for plumbing and guardrail checks only; do not present its output as a real answer.

## Part A — RAG

Run `python part_a_rag_demo.py --backend chroma`.

- Show all seven documents loading and the 41 section-level chunks.
- Explain the embedding model, ChromaDB, semantic similarity, top-K, and the
  exact-keyword comparison.
- Review the 12 answerable questions and their retrieved source, section, and score.
- Compare whole-document versus section chunks at K=1, 3, and 5.
- Discuss the unsupported-query scores and why they overlap with supported scores;
  explain why `MIN_SCORE` is only a warning signal.

## Part B — MCP

Run `python part_b_raw_demo.py`, then `The raw MCP implementation works, but the official MCP SDK implementation fails.

When I run:

python part_b_mcp_sdk_client.py

I receive:

mcp.shared.exceptions.MCPError: Connection closed

The error occurs during:

init = await session.initialize()

Please investigate the actual cause instead of rewriting the entire project.

Inspect these files:
- part_b_mcp_sdk_client.py
- part_b_mcp_sdk_server.py
- rag.py
- tools.py
- requirements.txt

Please perform the following:

1. Check whether the SDK server crashes during startup.
2. Check whether FastMCP is compatible with the installed MCP SDK version.
3. Verify that the server is launched using the correct Python interpreter and working directory.
4. Check whether any application logging or print statements interfere with stdout. MCP stdio transport requires stdout to contain only protocol messages.
5. Ensure startup errors and diagnostic messages go to stderr.
6. Check whether get_store("chunked") causes an exception before mcp.run().
7. Check that all three tools are registered correctly.
8. Add useful exception handling and diagnostic logging without hiding the original error.
9. Preserve the existing assignment requirements and tool names.
10. Do not modify the working raw JSON-RPC implementation.

After fixing the issue:
- Run the SDK server and client.
- Verify initialize, tools/list and tools/call.
- Verify all three tools.
- Test an invalid topic.
- Confirm that the SDK client exits cleanly.

Show me the root cause and explain exactly which files you changed.`.

- Show `initialize`, `notifications/initialized`, `tools/list`, and `tools/call`.
- Identify the three tools: `search_cafe_docs`, `list_topics`, and `get_document`.
- Demonstrate a valid search plus unknown-tool and invalid-argument handling.
- Trace a call from client to server to `tools.py` and back.
- Explain that MCP standardizes tool discovery/invocation; retrieval is implemented
  by the shared Python tool functions.

## Part C — One-shot LLM + RAG

Run `python part_c_llm_rag.py --llm anthropic --transport raw`, then run it again
with `--no-guard`.

- Demonstrate the six source-grounded questions and explain the LLM decision,
  validated MCP call, retrieved context, and final answer.
- Compare the strict and loose prompt using the same unavailable-information case:
  “Can the cafe provide a private room for a meeting?”
- Verify whether the strict answer declines unsupported information and cites
  source files/sections. Record the actual answers; do not use mock output as proof.

## Part D — ReAct agent

Run `python part_d_react_agent.py --llm anthropic --transport raw --max-steps 8`.

- Use the default multi-part Sunday/toddler/wheelchair/private-room challenge.
- Show multiple tool calls, observations, retained history, argument validation,
  duplicate prevention, and the iteration limit.
- Inspect the generated trace. Check the `Confirmed`, `Not confirmed`, and `Tips`
  sections and verify every factual claim against its cited passage.
- For a guardrail-only demonstration, set `$env:MOCK_CHAOS = "1"` and run with
  `--llm mock`; explain that the mock does not produce a factual answer.
- Explain one-shot versus iterative retrieval and one observed limitation.

## Automated checks

Run `python -m unittest discover -s tests -v`. Replace report placeholders only
with results you personally collected during the demonstration.

The tracked `traces/react_trace_20261128-*` files are historical traces for the
previous challenge, not evidence for the current multi-part question.
