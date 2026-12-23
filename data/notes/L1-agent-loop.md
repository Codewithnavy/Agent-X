# L1 — The agent loop (notes)

## 1. Three kinds of LLM systems — who decides the next step?
- **Augmented LLM**: one call (maybe with tools/retrieval). Decides nothing.
- **Workflow**: several LLM calls on a path written in YOUR code. Predictable, cheap, testable.
- **Agent**: the LLM decides the path — picks tools, reads results, decides when to stop.
Rule: use the simplest one that works. Agent only when the steps can't be known upfront.

## 2. The loop
```
messages = [user task]
repeat up to max_steps:
    resp = LLM(system, messages, tool_schemas)        # THINK
    messages += resp
    if no tool calls: return resp.text                # DONE
    for call in resp.tool_calls:
        result = run(call)                            # ACT  (our code, not the model!)
        messages += tool_result(call.id, result)      # OBSERVE
```

## 3. Things to remember
- The model never executes anything. A tool call is just JSON `{name, args}`; the harness runs it.
- The LLM is stateless — the whole `messages` list is sent on every call → context + cost grow each step.
- Tool errors go back as text so the model can self-correct (bad path, wrong arg, unknown tool).
- Truncate big tool outputs (context hygiene).
- `max_steps` = safety net against loops / runaway cost.
- Parallel tool calls: one assistant turn can ask for several tools; every result is matched by `tool_call_id`.
- Providers differ in format (Anthropic: tool_result blocks inside a user message; OpenAI: role "tool").
  Keep one neutral format and translate at the edge.
- Gemini 3 sends a thought signature with tool calls; it must be echoed back (`ToolCall.extra`).

## 4. Checkpoint questions
1. Why can't the LLM run a tool itself?
2. Why return tool errors to the model instead of raising?
3. Where does the agent's "memory" live right now? What breaks on long runs?
4. Why is `max_steps` necessary?
5. Workflow vs agent — when would you pick each for Job Copilot?
6. Why truncate tool results?
