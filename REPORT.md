# AI Engineering Practical Assignment - Knowledge Assistant for "The Wandering Kettle"
**Name:** [your name]  **ID:** [ID]  **Repo:** [your git URL]  **LLM used:** [provider/model]  **Backend:** ChromaDB (all-MiniLM-L6-v2)

> Draft scaffold. Text in [brackets] must be replaced with YOUR real outputs/screenshots. Rewrite explanations in your own words.

## 1. Architecture
Documents (`cafe_docs/*.txt`) -> `rag.py` (load, section chunking, embedding, ChromaDB) -> `tools.py` (3 tool functions) ->
MCP server (raw JSON-RPC and official SDK versions) -> MCP client -> LLM (Part C one-shot, Part D ReAct loop).
[Insert the diagram from README.]

## 2. Part A - RAG pipeline
**Pipeline.** `load_documents()` reads 7 text files; `section_chunks()` splits each at `##` headings (41 chunks) and attaches
metadata (`source`, `topic`, `section`); `collection.add()` makes ChromaDB embed each chunk with its default embedding model and
store the vectors; `collection.query()` embeds the question the same way and returns the nearest chunks (cosine distance).

**Concepts.** *Embedding model* maps text to a vector so that similar meaning = nearby vectors. *Vector database* stores the vectors
+ text + metadata and finds nearest neighbours quickly. *Similarity search* ranks chunks by cosine similarity to the query vector.
*Top-K* keeps only the K best chunks: small K = precise but may miss; large K = more recall but more noise/cost.
**Semantic vs keyword:** "[somewhere to sit with my furry friend]" matches no document by exact words (0 keyword hits) but semantic
search retrieves [faqs.txt § Can I bring my dog?] - [paste your chroma result].

**Test questions** [paste screenshot + fill table from your chroma run]
| # | Question | Retrieved (top-1) | Relevant? |
|---|---|---|---|
| 1 | Can I bring my dog? | [ ] | [ ] |
| 2-6 | ... | | |

**Improvement.** Baseline: one record per file. Improvement: one chunk per section + metadata (+ topic filter), tested at k = 1/3/5 on 12 questions.
[Paste table from section 4. Interpret: e.g. chunking returns ~5x less text per query at similar hit rate, so less noise/token cost;
whole-doc embeddings also dilute meaning because embedding models read a limited input length.]

## 3. Part B - MCP
**Raw JSON-RPC (stdio, one JSON per line).** Sanitized real exchange:
```
-> {"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"raw-client","version":"0.1.0"}}}
<- {"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{"listChanged":false}},"serverInfo":{"name":"wandering-kettle-raw","version":"0.1.0"}}}
-> {"jsonrpc":"2.0","method":"notifications/initialized"}
-> {"jsonrpc":"2.0","id":2,"method":"tools/list"}
<- {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"search_cafe_docs","description":"...","inputSchema":{...}}, ...]}}
-> {"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_cafe_docs","arguments":{"query":"can I bring my dog?","top_k":2}}}
<- {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"{\"results\":[{\"source\":\"faqs.txt\",\"section\":\"Can I bring my dog?\",\"score\":0.27,\"text\":\"...leash...\"}]}"}],"isError":false}}
```
(scores shown are from the TF-IDF test run; yours will differ with ChromaDB.)
- **initialize**: client and server agree on protocol version and capabilities; then the client sends `notifications/initialized`.
- **tools/list**: discovery - the server returns each tool's name, description and JSON Schema for arguments.
- **tools/call**: invocation - the client sends tool name + arguments; the result is `content` plus `isError`. Unknown tool = JSON-RPC error (-32602); a tool that fails = normal result with `isError: true`.

**SDK version.** Server: `part_b_mcp_sdk_server.py` (FastMCP, tools: `search_cafe_docs`, `list_topics`, `get_document`). Client: `part_b_mcp_sdk_client.py`
(`ClientSession` over stdio). The SDK performs the same handshake/list/call and generates the schema from type hints.
**Trace of one call:** client `session.call_tool()` -> JSON-RPC `tools/call` over stdio -> server routes to `search_cafe_docs` -> `tools.py` queries ChromaDB -> JSON text returned -> client receives `content[0].text`.
**MCP vs the tool:** MCP only standardizes how a client discovers and invokes a tool. The searching is done by ordinary Python (`tools.py` + ChromaDB); MCP never searches documents.

## 4. Part C - LLM + RAG
Flow: user question -> LLM replies with a JSON tool decision -> the application calls the MCP tool -> JSON passages returned -> passages + question go to the LLM -> grounded answer with citations.
[Table of 5+ questions and answers/screenshots.]
**Missing-information test:** "Do you offer catering for weddings?" -> [record what happened with the strict prompt, and with `--no-guard`].
Safeguards used: (1) strict answer prompt ("only use tool result; otherwise say you don't have it"), (2) `confidence_note` when best score < `MIN_SCORE`
(calibrated in Part A section 5: [chosen value + reasoning]). Limitation: a keyword-overlapping chunk ("offer takeaway") can still score high, hence both layers.

## 5. Part D - ReAct agent
Implementation: `run_agent()` in `part_d_react_agent.py`, ~60 lines, no framework. The LLM returns JSON (`action` or `final_answer`); the **application** validates and executes
the MCP tool; the observation is appended to `messages`; loop ends on final answer or `MAX_STEPS` (default 8, then a safe stop message listing sources found).
Guardrails: unknown tool, malformed/missing/mistyped arguments (checked against the MCP inputSchema), tool errors (`isError`), duplicate calls, final answer before any evidence, observation truncation.

**Trace for the challenge request** [paste traces/react_trace_*.md from your real run; need >= 3 iterations]
| Iter | LLM selected tool | Arguments | Observation | Next decision |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |
**Final answer** [paste; check it separates Confirmed / Not confirmed (cat policy) / Tips].

**One-shot vs ReAct.** One-shot (Part C): a single fixed decision -> one tool call -> answer; if the first retrieval misses a sub-question, nothing can recover. ReAct: decide -> act -> observe repeated;
each observation can change the next query, so multi-part and dependent questions are covered. *Reasoning/decision* = `llm.chat()` returning `thought` + action; *action* = `client.call_tool()` executed by the app; *observation* = the tool result appended to history.
**Limitation:** [e.g., relies on the LLM to split a multi-part question and to stop - it may stop early or repeat searches; context grows each step]. Fix: [planner step that lists sub-questions + coverage check before final answer; summarize/truncate old observations; lower MAX_STEPS and track per-sub-question evidence].

## 6. Reproducibility
See README.md. Environment: Python [3.x], chromadb [ver], mcp [ver], LLM [model].
