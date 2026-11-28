"""Tiny provider-agnostic chat wrapper: chat(system, messages) -> str.
We use a plain-text JSON protocol for tool decisions (see agent_core.py), so any chat model works
and the loop stays fully visible (no framework, no hidden tool-calling machinery).

  anthropic : needs ANTHROPIC_API_KEY (model via ANTHROPIC_MODEL, default claude-sonnet-4-6)
  openai    : needs OPENAI_API_KEY (model via OPENAI_MODEL). Also works with any OpenAI-compatible
              endpoint (Groq, Ollama, Gemini...) by setting OPENAI_BASE_URL.
  mock      : scripted offline stand-in, ONLY for testing the plumbing (not a real LLM!)
"""
from __future__ import annotations
import json
import os
import re


class AnthropicLLM:
    def __init__(self):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

    def chat(self, system, messages, max_tokens=1200):
        r = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system, messages=messages)
        return "".join(b.text for b in r.content if b.type == "text")


class OpenAILLM:
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI()
        # OPENAI_MODEL may be a comma-separated list; we rotate to the next one on rate limits
        self.models = [m.strip() for m in os.getenv("OPENAI_MODEL", "gpt-4o-mini").split(",")]
        self.model = self.models[0]

    def chat(self, system, messages, max_tokens=1200):
        import sys
        import time
        from openai import APIConnectionError, InternalServerError, RateLimitError
        delays = [5, 15, 30, 60]
        for attempt in range(len(delays) + 1):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, max_tokens=max_tokens, temperature=0,
                    messages=[{"role": "system", "content": system}] + messages)
                return r.choices[0].message.content or ""
            except (RateLimitError, APIConnectionError, InternalServerError) as e:
                if attempt == len(delays):
                    raise
                if len(self.models) > 1:
                    self.model = self.models[(self.models.index(self.model) + 1) % len(self.models)]
                print(f"  [llm] {type(e).__name__}: retrying in {delays[attempt]}s (model: {self.model})",
                      file=sys.stderr)
                time.sleep(delays[attempt])


class MockLLM:
    """Deterministic, rule-based. Mimics the JSON protocol so the loop/MCP plumbing can be tested
    without an API key. MOCK_CHAOS=1 makes it emit a bad tool name and bad arguments first."""

    def chat(self, system, messages, max_tokens=1200):
        mode = re.search(r"\[\[MODE:(\w+)\]\]", system).group(1)
        if mode == "decide":
            q = messages[-1]["content"]
            return json.dumps({"thought": "The question is about the cafe; search the docs.",
                               "action": {"tool": "search_cafe_docs", "arguments": {"query": q, "top_k": 3}}})
        if mode == "answer":
            ctx = json.loads(messages[-1]["content"].split("TOOL RESULT (JSON):\n", 1)[1])
            if ctx.get("confidence_note") or not ctx["results"]:
                return "[MOCK] I don't have that information in the cafe's documents."
            r = ctx["results"][0]
            return f"[MOCK] According to {r['source']} ({r['section']}): {r['text'].split(chr(10), 1)[-1]}"
        return self._react(messages)

    def _react(self, messages):
        n = sum(1 for m in messages if m["role"] == "assistant")        # decisions made so far
        chaos = os.getenv("MOCK_CHAOS") == "1"
        if chaos and n == 0:      # invalid tool name
            return json.dumps({"thought": "try a tool", "action": {"tool": "search_docs", "arguments": {"q": "x"}}})
        if chaos and n == 1:      # malformed arguments (string instead of object)
            return json.dumps({"thought": "try again", "action": {"tool": "search_cafe_docs", "arguments": "patio"}})
        if chaos and n == 2:      # valid call that fails inside the tool (isError=true)
            return json.dumps({"thought": "read a document", "action": {"tool": "get_document", "arguments": {"topic": "nope"}}})
        plan = [("search_cafe_docs", {"query": "outdoor patio seating with pets", "top_k": 3}),
                ("search_cafe_docs", {"query": "food menu options vegan vegetarian gluten-free", "top_k": 3}),
                ("search_cafe_docs", {"query": "allergy allergens cross-contact animals", "top_k": 3}),
                ("search_cafe_docs", {"query": "can I bring a cat or other animals", "top_k": 2, "topic": "faqs"})]
        k = n - (3 if chaos else 0)
        if k < len(plan):
            tool, args = plan[k]
            return json.dumps({"thought": f"[mock] step {k + 1}: gather evidence", "action": {"tool": tool, "arguments": args}})
        obs = [m["content"] for m in messages if m["role"] == "user" and m["content"].startswith("Observation")]
        srcs = sorted(set(re.findall(r'"source": "([\w.]+)"', "\n".join(obs))))
        return json.dumps({"thought": "[mock] enough evidence", "final_answer":
            "[MOCK ANSWER] Confirmed (see sources: " + ", ".join(srcs) + "): dogs on leash may use the patio; indoor is "
            "animal-free; menu and allergen lists retrieved. NOT confirmed: whether cats are allowed - the docs have "
            "no rule for cats, please contact the cafe."})


def make_llm(kind=None):
    kind = kind or os.getenv("LLM", "anthropic")
    return {"anthropic": AnthropicLLM, "openai": OpenAILLM, "mock": MockLLM}[kind]()
