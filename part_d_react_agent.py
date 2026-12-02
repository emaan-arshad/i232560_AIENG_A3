"""PART D: an iterative ReAct agent written by hand (no agent framework).

   Thought/Reasoning : the LLM decides what is still missing           (llm.chat)
   Action            : the LLM names a tool + arguments; the APP runs it  (client.call_tool)
   Observation       : tool output is appended to the history and fed back to the LLM
 ...repeat until the LLM returns a final_answer, or MAX_STEPS is hit.

Usage: python part_d_react_agent.py [--llm anthropic|openai|mock] [--transport raw|sdk] [--ask "..."] """
import argparse
import json
import os
import time
from pathlib import Path
from agent_core import DecisionError, parse_decision, render_tools, result_summary, validate_args
from evaluation_questions import REACT_CHALLENGE
from llm import make_llm
from mcp_client import make_client

MAX_STEPS = int(os.getenv("MAX_STEPS", "8"))
OBS_LIMIT = 4000     # characters of a tool result kept in history (context-growth control)

CHALLENGE = REACT_CHALLENGE

SYSTEM = """[[MODE:react]]
You are the knowledge assistant for The Wandering Kettle cafe. You work in a loop: think, optionally call
a tool, read the observation, and repeat until you have enough evidence.

TOOLS (provided by an MCP server; the application executes them for you):
{tools}

On every turn reply with EXACTLY ONE JSON object and nothing else:
  {"thought": "<what is known, what is still missing>", "action": {"tool": "<name>", "arguments": {...}}}
  {"thought": "<why the evidence is sufficient>", "final_answer": "<answer for the guest>"}

RULES
1. Break multi-part questions into parts and gather evidence for EACH part before answering.
2. Never answer cafe questions from memory. Use only facts from Observations.
3. Do not repeat a tool call you already made. Refine the query or pick another tool if results are weak.
4. If a tool returns an error, read it and correct your call. A LOW CONFIDENCE note means the info is probably absent.
5. The final_answer must have three parts:
   Confirmed - facts with sources like [hours.txt § Regular Hours]
   Not confirmed - things the documents do not say (do NOT guess; suggest contacting the cafe)
   Tips - practical next steps based only on confirmed facts."""


def run_agent(question, client, llm, max_steps=MAX_STEPS, verbose=True):
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    tools = client.list_tools()                                   # discovery via MCP tools/list
    spec = {t["name"]: t for t in tools}
    system = SYSTEM.replace("{tools}", render_tools(tools))
    messages = [{"role": "user", "content": question}]            # history kept across iterations
    trace, seen, good_calls = [], {}, 0

    def log(s=""):
        if verbose:
            print(s)

    def feedback(rec, text, tag):
        rec["error"] = f"{tag}: {text}"
        messages.append({"role": "user", "content": f"SYSTEM NOTICE ({tag}): {text}"})
        log(f"  !! {tag}: {text}")

    for step in range(1, max_steps + 1):
        log(f"\n--- Iteration {step}/{max_steps} " + "-" * 40)
        raw = llm.chat(system, messages)                          # REASON + DECIDE (LLM)
        messages.append({"role": "assistant", "content": raw})
        rec = {"step": step, "llm_raw": raw}
        trace.append(rec)
        try:
            d = parse_decision(raw)
        except DecisionError as e:
            feedback(rec, f"{e}. Reply with one valid JSON object.", "INVALID_DECISION")
            continue
        rec["thought"] = d.get("thought", "")
        log(f"  THOUGHT : {rec['thought']}")

        if "final_answer" in d:
            if good_calls == 0:                                   # guard: must consult tools first
                feedback(rec, "You have not used any tool yet. Retrieve evidence before answering.", "NO_EVIDENCE")
                continue
            rec["final_answer"] = d["final_answer"]
            if not _has_required_sections(d["final_answer"]):
                feedback(
                    rec,
                    "Format the final answer with Confirmed, Not confirmed, and Tips sections.",
                    "FINAL_FORMAT",
                )
                continue
            log("  DECISION: FINAL ANSWER")
            return d["final_answer"], trace

        name, args = d["action"]["tool"], d["action"].get("arguments", {})
        rec["action"] = {"tool": name, "arguments": args}
        log(f"  ACTION  : {name}({json.dumps(args)})")
        if name not in spec:                                      # invalid tool name
            feedback(rec, f"Unknown tool '{name}'. Available tools: {sorted(spec)}.", "UNKNOWN_TOOL")
            continue
        if errs := validate_args(spec[name], args):               # malformed arguments
            feedback(rec, f"Bad arguments for {name}: {'; '.join(errs)}.", "BAD_ARGUMENTS")
            continue
        key = (name, json.dumps(args, sort_keys=True))
        if key in seen:                                           # repeated-call guard
            feedback(rec, f"You already made this exact call at step {seen[key]}. Use that result or change the call.", "DUPLICATE_CALL")
            continue
        seen[key] = step
        try:                                                      # ACT (application executes the tool)
            text, is_err = client.call_tool(name, args)
        except Exception as e:                                    # transport / protocol failure
            text, is_err = f"{type(e).__name__}: {e}", True
        rec["observation"], rec["tool_error"] = text, is_err
        if not is_err:
            good_calls += 1
        shown = text if len(text) <= OBS_LIMIT else text[:OBS_LIMIT] + "\n...[truncated]"
        log(f"  OBSERVE : {'TOOL ERROR - ' if is_err else ''}{result_summary(text)}")
        messages.append({"role": "user", "content":               # OBSERVATION back to the LLM
                         f"Observation (tool={name}, step={step}, error={is_err}):\n{shown}"})

    sources = sorted({s for r in trace for s in _sources(r.get("observation", ""))})
    msg = (
        f"Confirmed - Retrieved sources: {', '.join(sources) or 'none'}.\n"
        f"Not confirmed - I could not resolve every part within {max_steps} steps.\n"
        "Tips - Contact the cafe directly or rephrase the unanswered parts."
    )
    return msg, trace


def _sources(obs):
    try:
        return [r["source"] for r in json.loads(obs).get("results", [])]
    except Exception:
        return []


def _has_required_sections(answer):
    headings = {
        line.strip().lstrip("#*- ").lower()
        for line in answer.splitlines()
    }
    return all(
        any(line.startswith(label) for line in headings)
        for label in ("confirmed", "not confirmed", "tips")
    )


def save_trace(question, answer, trace, transport, llm_name):
    out = Path(__file__).parent / "traces"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out / f"react_trace_{stamp}.json").write_text(json.dumps(
        {"question": question, "final_answer": answer, "transport": transport, "llm": llm_name, "steps": trace}, indent=2))
    lines = [f"# ReAct trace\n\n**Question:** {question}\n"]
    for r in trace:
        lines.append(f"## Iteration {r['step']}\n- **Thought:** {r.get('thought', '')}")
        if "action" in r:
            lines.append(f"- **Action:** `{r['action']['tool']}` args=`{json.dumps(r['action']['arguments'])}`")
        if "observation" in r:
            lines.append(f"- **Observation:** {result_summary(r['observation'], 400)}")
        if "error" in r:
            lines.append(f"- **Guardrail triggered:** {r['error']}")
        if "final_answer" in r:
            lines.append("- **Decision:** final answer")
    lines.append(f"\n## Final answer\n\n{answer}\n")
    (out / f"react_trace_{stamp}.md").write_text("\n".join(lines))
    return out / f"react_trace_{stamp}.md"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=None)
    ap.add_argument("--transport", default="raw", choices=["raw", "sdk"])
    ap.add_argument("--ask", default=CHALLENGE)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    a = ap.parse_args()
    if a.max_steps < 1:
        ap.error("--max-steps must be a positive integer")
    client, llm = make_client(a.transport), make_llm(a.llm)
    try:
        print(f"USER: {a.ask}")
        final, trace = run_agent(a.ask, client, llm, a.max_steps)
        print("\n" + "=" * 60 + "\nFINAL ANSWER\n" + "=" * 60 + f"\n{final}\n")
        print("trace saved to", save_trace(
            a.ask, final, trace, a.transport, a.llm or os.getenv("LLM", "anthropic")
        ))
    finally:
        client.close()
