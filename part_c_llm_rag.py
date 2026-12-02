"""PART C: one-shot LLM + MCP tool + RAG.
   question -> LLM decides on a tool -> APP calls the MCP tool -> context returned -> LLM answers.
Usage: python part_c_llm_rag.py [--llm anthropic|openai|mock] [--transport raw|sdk] [--ask "..."] [--no-guard]"""
import argparse
import json
from agent_core import DecisionError, parse_decision, render_tools, validate_args
from evaluation_questions import PART_C_QUESTIONS
from llm import make_llm
from mcp_client import make_client

DECIDE_SYS = """[[MODE:decide]]
You are the assistant for The Wandering Kettle cafe. You can use these tools (via MCP):
{tools}
Reply with ONE JSON object and nothing else:
  {"thought": "...", "action": {"tool": "<name>", "arguments": {...}}}   to use a tool, or
  {"thought": "...", "final_answer": "..."}                              for greetings/small talk only.
Any question about the cafe MUST use a tool."""

ANSWER_STRICT = """[[MODE:answer]]
You answer questions about The Wandering Kettle cafe using ONLY the TOOL RESULT provided.
- Cite the source file and section for each fact, like [faqs.txt § Do you have Wi-Fi?].
- Check that a passage directly supports each requested fact; similarity alone is not evidence.
- If no passage supports the answer (or there is a LOW CONFIDENCE note), say clearly:
  "I don't have that information in the cafe's documents." Do NOT guess or use outside knowledge.
- Be concise."""

ANSWER_LOOSE = """[[MODE:answer]]
You are a helpful assistant for The Wandering Kettle cafe. Use the context if it helps and answer the question."""


def answer(question, client, llm, tools, strict=True, verbose=True):
    spec = {t["name"]: t for t in tools}
    system = DECIDE_SYS.replace("{tools}", render_tools(tools))
    raw = llm.chat(system, [{"role": "user", "content": question}])           # 1. LLM tool decision
    try:
        d = parse_decision(raw)
    except DecisionError as e:
        return f"(could not parse model decision: {e})"
    if "final_answer" in d:
        return d["final_answer"]
    name, args = d["action"]["tool"], d["action"].get("arguments", {})
    if name not in spec:
        return f"(invalid tool call: unknown tool {name!r})"
    if errs := validate_args(spec[name], args):
        return f"(invalid arguments for {name}: {'; '.join(errs)})"
    if verbose:
        print(f"  [LLM decision]  call {name}({json.dumps(args)})")
    result, is_err = client.call_tool(name, args)                             # 2. APP -> MCP tool call
    if is_err:
        return f"(MCP tool error from {name}: {result})"
    if verbose:
        from agent_core import result_summary
        print(f"  [MCP result]    {result_summary(result)}")
    user = f"QUESTION: {question}\n\nTOOL RESULT (JSON):\n{result}"             # 3. context -> LLM
    return llm.chat(ANSWER_STRICT if strict else ANSWER_LOOSE, [{"role": "user", "content": user}])


QUESTIONS = [case.question for case in PART_C_QUESTIONS]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=None)
    ap.add_argument("--transport", default="raw", choices=["raw", "sdk"])
    ap.add_argument("--ask")
    ap.add_argument("--no-guard", action="store_true", help="loose prompt (to show fabrication risk)")
    a = ap.parse_args()
    client, llm = make_client(a.transport), make_llm(a.llm)
    try:
        tools = client.list_tools()
        for q in ([a.ask] if a.ask else QUESTIONS):
            print(f"\n=== USER: {q}")
            print("  [ANSWER]", answer(q, client, llm, tools, strict=not a.no_guard))
    finally:
        client.close()
