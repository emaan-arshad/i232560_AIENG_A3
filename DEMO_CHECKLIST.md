# Video demo checklist (say these things on camera)

**Part A** - run `part_a_rag_demo.py --backend chroma`
- [1] show the run. [2] point at: load_documents -> section_chunks -> `col.add()` (embeds) -> `col.query()` in `rag.py`
- [3] 5+ questions: read each retrieved source/section, say "relevant / not relevant" and why
- [4] explain embedding model, vector DB, similarity (cosine), top-K; use the "furry friend" example (section 3)
- [5] improvement table (section 4): whole-doc vs chunked + metadata, k=1/3/5; state which wins and the trade-off
**Part B** - `part_b_raw_demo.py`, then `part_b_mcp_sdk_client.py`
- [6-7] show the initialize request/response, `notifications/initialized`, `tools/list`, `tools/call`; say what each is for
- [8-9] name the server file, the client file, and 2+ tools (search_cafe_docs, list_topics, get_document)
- [10] trace one call: client -> server -> tools.py -> back. [11] "MCP standardizes discovery+invocation; tools.py does the search"
**Part C** - `part_c_llm_rag.py`
- [12-13] six questions; [14] narrate: question -> LLM decision -> MCP call -> context -> answer
- [15] wedding catering question: did it say "not available"? Then run `--no-guard` and compare; explain prompt + score guard
**Part D** - `part_d_react_agent.py`
- [16-19] show the loop in the code (`run_agent`): LLM decides, app executes, history, MAX_STEPS, error handling
  (run `MOCK_CHAOS=1 ... --llm mock` briefly to show UNKNOWN_TOOL / BAD_ARGUMENTS feedback)
- Run the challenge request (multi-call) and a simple question (`--ask "What time do you open on Sunday?"`) that stops after 1-2 calls
- [20] point out Confirmed / Not confirmed in the final answer (cat policy is NOT in the docs)
- Explain one-shot vs ReAct, where Reason/Act/Observe happen, and one limitation + fix
