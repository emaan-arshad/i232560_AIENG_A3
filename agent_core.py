"""Shared helpers for Parts C and D: decision parsing + argument validation + prompt pieces."""
from __future__ import annotations
import json
from tool_contracts import validate_arguments as validate_args


class DecisionError(Exception):
    pass


def parse_decision(raw: str) -> dict:
    """Extract exactly one JSON object from the model output and check its shape."""
    text = raw.strip().replace("```json", "```").strip("`").strip()
    start = text.find("{")
    if start < 0:
        raise DecisionError("no JSON object found in your reply")
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as e:
        raise DecisionError(f"malformed JSON ({e.msg})") from e
    if not isinstance(obj, dict):
        raise DecisionError("top-level JSON must be an object")
    has_a, has_f = "action" in obj, "final_answer" in obj
    if has_a == has_f:
        raise DecisionError('reply must contain exactly one of "action" or "final_answer"')
    if has_a:
        a = obj["action"]
        if not isinstance(a, dict) or not isinstance(a.get("tool"), str):
            raise DecisionError('"action" must be {"tool": <string>, "arguments": {...}}')
    elif not isinstance(obj["final_answer"], str) or not obj["final_answer"].strip():
        raise DecisionError('"final_answer" must be a non-empty string')
    return obj


def render_tools(tools: list[dict]) -> str:
    lines = []
    for t in tools:
        props, req = t["inputSchema"].get("properties", {}), t["inputSchema"].get("required", [])
        sig = ", ".join(f"{k}: {v.get('type')}{'' if k in req else ' (optional)'}" for k, v in props.items())
        lines.append(f"- {t['name']}({sig})\n    {' '.join((t.get('description') or '').split())}")
    return "\n".join(lines)


def result_summary(text: str, limit=220) -> str:
    """One-line summary of a search_cafe_docs result for trace printing."""
    try:
        d = json.loads(text)
        if isinstance(d, dict) and "results" in d:
            return "; ".join(f"{r['source']} § {r['section']} ({r['score']})" for r in d["results"]) or "(no results)"
    except Exception:
        pass
    t = " ".join(text.split())
    return t[:limit] + ("..." if len(t) > limit else "")
