# The Wandering Kettle - Knowledge Assistant (RAG + MCP + ReAct)

```
cafe_docs/*.txt  --(rag.py: load, chunk, embed, store)-->  ChromaDB
                                    |
                              tools.py  (search_cafe_docs, list_topics, get_document)   <- the real functionality
                               /          \
   part_b_raw_jsonrpc_server.py        part_b_mcp_sdk_server.py      <- MCP wrappers (raw JSON-RPC / official SDK)
                               \          /
                         mcp_client.py (RawStdioClient | SdkStdioClient)
                                    |
              part_c_llm_rag.py (one-shot)      part_d_react_agent.py (iterative loop)
                                    |
                                  llm.py (Anthropic | OpenAI-compatible | mock)
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...                      # or: export OPENAI_API_KEY=... and use --llm openai
```
The first ChromaDB run downloads the embedding model (all-MiniLM-L6-v2, ~80 MB).
Free/other LLMs: set `OPENAI_BASE_URL` (Groq, Ollama, Gemini's OpenAI-compatible endpoint) + `OPENAI_MODEL`, use `--llm openai`.

## Run, in order
| Part | Command |
|---|---|
| A | `python part_a_rag_demo.py --backend chroma` |
| B (raw JSON-RPC) | `python part_b_raw_demo.py` |
| B (SDK) | `python part_b_mcp_sdk_client.py` |
| C | `python part_c_llm_rag.py` (add `--ask "..."`, `--transport sdk`, `--no-guard`) |
| D | `python part_d_react_agent.py` (add `--transport sdk`, `--ask "..."`, `--max-steps 3`) |

Plumbing test without an API key: add `--llm mock` (scripted, NOT a real LLM). `MOCK_CHAOS=1` makes the mock
produce a bad tool name / bad arguments first, to exercise the Part D guardrails.
`RAG_BACKEND=tfidf` uses a lexical fallback if ChromaDB cannot be installed (not for the final submission).
Part D writes a trace to `traces/react_trace_*.md|json` - use it for the report.

## Status of this code
Verified in a sandbox without internet: the raw JSON-RPC server/client, tools, ReAct loop + all guardrails,
Part C flow (TF-IDF backend + mock LLM). NOT executed there (needs network): ChromaDB embeddings, the MCP SDK
server/client, and real LLM calls. Expect to tune `MIN_SCORE` (Part A section 5) and possibly fix small SDK-version differences.
