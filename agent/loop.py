"""
THE AGENT LOOP — the heart of every agent (Claude Code, Cursor, Devin... all of them).

    while not done:
        response = LLM(system + history + tool_schemas)     # THINK
        if response has no tool calls:  return answer        # DONE
        for each tool call: result = run_tool(...)           # ACT
        history += [response, results]                       # OBSERVE  -> loop again

That's it. Everything "advanced" (memory, planning, multi-agent, evals, guardrails)
is built AROUND this loop. The code around the loop is called the HARNESS.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .memory import Summarizer, compact, size
from .tools import ToolRegistry

SYSTEM_PROMPT = """You are Job Copilot, an AI agent that helps the user land an AI Engineer role.

You can use tools to read the user's files, fetch web pages and save reports.
How to work:
1. First gather facts with tools (resume, job description). Never invent facts about the user.
2. Think step by step, then act. You may call several independent tools at once.
3. If a tool returns an ERROR, read it and fix your next call instead of giving up.
4. Save final deliverables with write_file into output/.
5. To remember a job application for later runs, use track_application; to recall, use list_applications.
6. For questions about what the user learned or wrote, use search_notes and cite the [source > heading].
7. When finished, reply with a short summary of what you did and where the file is. Do not call more tools then.
"""


@dataclass
class RunResult:
    answer: str
    messages: list[dict]
    steps: int
    usage: dict = field(default_factory=lambda: {"in": 0, "out": 0})
    stopped_reason: str = "done"


def _preview(s: str, n: int = 160) -> str:
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[:n] + "…"


def run_agent(task: str, llm, registry: ToolRegistry, system: str = SYSTEM_PROMPT,
              max_steps: int = 12, verbose: bool = True, max_context_chars: int | None = 16000,
              summarize: bool = False) -> RunResult:
    messages: list[dict] = [{"role": "user", "content": task}]
    usage = {"in": 0, "out": 0}
    log = print if verbose else (lambda *a, **k: None)
    summarizer = Summarizer(llm) if summarize else None

    for step in range(1, max_steps + 1):
        # ---------------- THINK ----------------
        t0 = time.time()
        # Short-term memory: send a smaller VIEW when the history is too big; `messages` stays complete
        view = messages
        if max_context_chars and summarizer:
            try:
                view = summarizer.view(messages, max_context_chars)
                if size(view) >= size(messages):     # a long summary can be bigger than what it replaced
                    view = compact(messages, max_context_chars)
            except Exception as e:      # a failed summary must not kill the run: fall back to masking
                log(f"\n⚠️  summary failed ({type(e).__name__}), masking instead")
                view = compact(messages, max_context_chars)
        elif max_context_chars:
            view = compact(messages, max_context_chars)
        if view is not messages:
            log(f"\n🗜️  context compacted: {size(messages)} → {size(view)} chars")
        resp = llm.chat(system, view, registry.schemas())
        for k in usage:
            usage[k] += resp.usage.get(k, 0) + (summarizer.usage[k] if summarizer else 0)
        if summarizer:
            summarizer.usage = {"in": 0, "out": 0}   # counted now, don't count again
        messages.append({"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls})
        log(f"\n━━ step {step} ━━ ({time.time() - t0:.1f}s, tokens in/out so far {usage['in']}/{usage['out']})")
        if resp.text:
            log(f"🧠 {_preview(resp.text, 300)}")

        # ---------------- DONE? ----------------
        if not resp.tool_calls:
            return RunResult(resp.text, messages, step, usage)

        # ---------------- ACT + OBSERVE ----------------
        for call in resp.tool_calls:
            log(f"🔧 {call.name}({_preview(json.dumps(call.args, ensure_ascii=False), 120)})")
            result, is_error = (call.error, True) if call.error else registry.execute(call.name, call.args)
            log(f"   {'❌' if is_error else '✅'} {_preview(result)}")
            messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                             "content": result, "is_error": is_error})

    # Safety net: never loop forever (runaway cost!)
    return RunResult("Stopped: reached max_steps without finishing.", messages, max_steps, usage, "max_steps")
