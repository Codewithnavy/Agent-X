"""
LLM layer — the "brain" of the agent.

KEY IDEA: Every LLM provider (Anthropic, OpenAI, Groq, Gemini, Ollama) speaks a
slightly different message format. We keep ONE neutral format inside our agent
and translate at the edge. That way the agent loop never cares which model runs it.

Neutral message format (a plain list of dicts):
    {"role": "user",      "content": "text"}
    {"role": "assistant", "content": "text", "tool_calls": [ToolCall, ...]}
    {"role": "tool",      "tool_call_id": "...", "name": "...", "content": "result", "is_error": bool}
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict
    extra: dict = field(default_factory=dict)   # provider-specific fields we must echo back
                                                # (e.g. Gemini 3 "thought signatures")
    error: str = ""                             # set when the call arrived broken: don't run it, report it


@dataclass
class LLMResponse:
    text: str                                   # what the model "said" (its reasoning / final answer)
    tool_calls: list[ToolCall] = field(default_factory=list)   # actions it wants to take
    usage: dict = field(default_factory=dict)   # tokens in/out -> cost tracking


# --------------------------------------------------------------------------- #
# Anthropic (Claude)
# --------------------------------------------------------------------------- #
class AnthropicLLM:
    def __init__(self, model: str | None = None, max_tokens: int = 4096):
        import anthropic
        self.client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
        self.model = model or os.getenv("MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=self.to_provider(messages),
            tools=[{"name": t["name"], "description": t["description"],
                    "input_schema": t["parameters"]} for t in tools],
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, b.input) for b in resp.content if b.type == "tool_use"]
        return LLMResponse(text, calls, {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens})

    @staticmethod
    def to_provider(messages: list[dict]) -> list[dict]:
        """Neutral -> Anthropic. Tool results go back as a *user* message with tool_result blocks."""
        out: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                blocks = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for c in m.get("tool_calls", []):
                    blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.args})
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if m.get("is_error"):
                    block["is_error"] = True
                prev = out[-1] if out else None
                # Several parallel tool results must be merged into ONE user message
                if prev and prev["role"] == "user" and isinstance(prev["content"], list) \
                        and prev["content"] and prev["content"][0].get("type") == "tool_result":
                    prev["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
        return out


# --------------------------------------------------------------------------- #
# OpenAI-compatible (OpenAI, Groq, Gemini, Ollama, OpenRouter ... same API shape)
# --------------------------------------------------------------------------- #
OPENAI_COMPAT_URLS = {
    "openai": None,
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "ollama": "http://localhost:11434/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}


class OpenAICompatLLM:
    def __init__(self, provider: str = "openai", model: str | None = None):
        from openai import OpenAI
        base_url = os.getenv("BASE_URL") or OPENAI_COMPAT_URLS.get(provider)
        api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "ollama"
        # max_retries: the SDK auto-retries 429 (rate limit) / 5xx with backoff — free tiers hit 429 a lot
        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=5)
        self.model = model or os.getenv("MODEL")
        if not self.model:
            raise ValueError("Set MODEL in .env for this provider (e.g. a tool-calling model name).")

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        from openai import BadRequestError
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=self.to_provider(system, messages),
                tools=[{"type": "function", "function": t} for t in tools] or None,
            )
        except BadRequestError as e:
            rejected = self._rejected_call(e)
            if rejected is None:
                raise                                    # a real bug in OUR request: don't hide it
            return LLMResponse("", [rejected])
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            error = ""
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as e:
                args, error = {}, f"ERROR: tool arguments were not valid JSON: {e}"
            # Keep unknown fields (Gemini puts its thought signature in `extra_content`)
            extra = {k: v for k, v in (getattr(tc, "model_extra", None) or {}).items() if v is not None}
            calls.append(ToolCall(tc.id, tc.function.name, args, extra, error))
        usage = {"in": getattr(resp.usage, "prompt_tokens", 0), "out": getattr(resp.usage, "completion_tokens", 0)}
        return LLMResponse(msg.content or "", calls, usage)

    @staticmethod
    def _rejected_call(e) -> ToolCall | None:
        """Some providers (Groq) validate tool calls themselves and answer HTTP 400 when the MODEL
        wrote a bad one. That is a model mistake, so turn it into a failed tool call it can fix."""
        body = e.body if isinstance(e.body, dict) else {}
        if body.get("code") != "tool_use_failed" and "failed_generation" not in body:
            return None
        name = re.search(r'"name"\s*:\s*"([\w-]+)"', str(body.get("failed_generation") or ""))
        reason = str(body.get("message") or e)[:800]
        return ToolCall(f"call_{uuid.uuid4().hex[:12]}", name.group(1) if name else "invalid_tool_call", {},
                        error=f"ERROR: tool call rejected, nothing was run: {reason}")

    @staticmethod
    def to_provider(system: str, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                item = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    item["tool_calls"] = [{"id": c.id, "type": "function",
                                           "function": {"name": c.name, "arguments": json.dumps(c.args)},
                                           **c.extra}                      # echo signatures back
                                          for c in m["tool_calls"]]
                out.append(item)
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        return out


# --------------------------------------------------------------------------- #
# Mock — scripted responses. Lets us TEST the agent loop with zero API cost.
# (Real AI engineers test their harness without burning tokens!)
# --------------------------------------------------------------------------- #
class MockLLM:
    def __init__(self, script: list[LLMResponse]):
        self.script = list(script)
        self.calls: list[dict] = []          # what the agent sent us, for assertions

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls.append({"system": system, "messages": [dict(m) for m in messages], "tools": tools})
        if not self.script:
            return LLMResponse("(mock) script finished.")
        return self.script.pop(0)


def list_models():
    """Print model ids your key can use:  python -m agent.llm"""
    from dotenv import load_dotenv
    load_dotenv()
    llm = get_llm() if os.getenv("PROVIDER", "anthropic") == "anthropic" else None
    if llm:
        for m in llm.client.models.list():
            print(m.id)
        return
    from openai import OpenAI
    provider = os.getenv("PROVIDER").lower()
    client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("BASE_URL") or OPENAI_COMPAT_URLS.get(provider))
    for m in client.models.list():
        print(m.id)


def get_llm():
    """Pick a provider from env. PROVIDER=anthropic | openai | groq | gemini | ollama | openrouter"""
    provider = os.getenv("PROVIDER", "anthropic").lower()
    if provider == "anthropic":
        return AnthropicLLM()
    return OpenAICompatLLM(provider)


if __name__ == "__main__":
    list_models()
