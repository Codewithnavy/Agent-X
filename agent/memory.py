"""
Short-term memory (Level 3): keep what we SEND to the model small.

KEY IDEA: `messages` is the full log of the run and is never changed. Before each LLM call we
build a smaller VIEW of it. Rules:
  1. messages[0] (the task) is always kept.
  2. The last few steps are kept in full: the model is working on them right now.
  3. Older big tool results / big tool arguments are replaced by a one-line note that says
     how to get them back ("observation masking"). A tool call and its result are always
     kept as a pair, or the provider rejects the request.
"""
from __future__ import annotations

import json
from dataclasses import replace

MASK_MIN_CHARS = 300   # smaller items are cheap to keep and often useful (errors, "Saved ..." notes)


def size(messages: list[dict]) -> int:
    """Rough context size in characters (about 4 chars per token). Same input -> same answer."""
    total = 0
    for m in messages:
        total += len(m.get("content") or "")
        total += sum(len(json.dumps(c.args)) for c in m.get("tool_calls") or [])
    return total


def _steps(messages: list[dict]) -> list[list[int]]:
    """Indexes grouped by step: an assistant message plus the tool results that answer it."""
    steps: list[list[int]] = []
    for i, m in enumerate(messages[1:], 1):
        if m["role"] == "assistant" or not steps:
            steps.append([i])
        else:
            steps[-1].append(i)
    return steps


def compact(messages: list[dict], max_chars: int, keep_steps: int = 2) -> list[dict]:
    """Return a smaller copy of messages if they are over max_chars. The input is not changed."""
    if size(messages) <= max_chars:
        return messages
    view = list(messages)
    calls = {c.id: c for m in messages for c in m.get("tool_calls") or []}
    for step in _steps(messages)[:-keep_steps or None]:
        for i in step:
            m = view[i]
            if m["role"] == "tool" and not m.get("is_error") and len(m["content"]) > MASK_MIN_CHARS:
                c = calls.get(m["tool_call_id"])
                args = json.dumps(c.args, ensure_ascii=False) if c else "?"
                view[i] = {**m, "content": f"[old result removed to save context: {len(m['content'])} chars "
                                           f"from {m['name']}({args}). Call it again if you need it.]"}
            elif m["role"] == "assistant" and m.get("tool_calls"):
                view[i] = {**m, "tool_calls": [
                    replace(c, args={"_omitted": f"{len(json.dumps(c.args))} chars of old arguments removed"})
                    if len(json.dumps(c.args)) > MASK_MIN_CHARS else c
                    for c in m["tool_calls"]]}
    return view


SUMMARY_PROMPT = """You compress an AI agent's work log so it can continue with less context.
Write at most 12 short bullet points:
- what was done, which tools ran, file paths, URLs and exact numbers
- errors and how they were fixed
- what is still left to do
Do not quote long text. You cannot keep exact wording, so the agent must re-read a file
when it needs an exact quote."""


def _render(messages: list[dict], cap: int = 1500) -> str:
    """Turn messages into a plain transcript for the summarizer, cutting long results."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            if m.get("content"):
                out.append(f"AGENT: {m['content'][:cap]}")
            out += [f"CALL: {c.name}({json.dumps(c.args, ensure_ascii=False)[:300]})" for c in m.get("tool_calls") or []]
        elif m["role"] == "tool":
            out.append(f"RESULT of {m['name']}{' (ERROR)' if m.get('is_error') else ''}: {m['content'][:cap]}")
    return "\n".join(out)


class Summarizer:
    """Like compact(), but old steps become an LLM-written summary instead of one-line notes.
    It updates the summary only with NEW old steps, so each step is summarized once."""

    def __init__(self, llm, keep_steps: int = 2):
        self.llm, self.keep_steps = llm, keep_steps
        self.text, self.covered = "", 1          # summary so far; messages[1:covered] are in it
        self.usage = {"in": 0, "out": 0}         # the summary calls cost tokens too: count them

    def view(self, messages: list[dict], max_chars: int) -> list[dict]:
        old = _steps(messages)[:-self.keep_steps]
        if size(messages) <= max_chars or not old:
            return messages
        end = old[-1][-1] + 1                    # first message we keep in full
        if end > self.covered:
            log = (f"Summary so far:\n{self.text}\n\nNew log:\n" if self.text else "") + _render(messages[self.covered:end])
            resp = self.llm.chat(SUMMARY_PROMPT, [{"role": "user", "content": log}], [])
            for k in self.usage:
                self.usage[k] += resp.usage.get(k, 0)
            self.text, self.covered = resp.text.strip(), end
        task = {**messages[0], "content": f"{messages[0]['content']}\n\n[Summary of your earlier steps]\n{self.text}"}
        return [task] + messages[self.covered:]
