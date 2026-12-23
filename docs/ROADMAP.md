# Roadmap — one agent, all of agent engineering

Target: done by Sunday 9 PM. Each level adds ONE concept to the same Job Copilot agent.

| Level | Concept | What gets added to Job Copilot | Key interview topics | Status |
|---|---|---|---|---|
| L1 | Raw agent loop | LLM + tools + loop, no framework | augmented LLM vs workflow vs agent, tool calling, ReAct | ✅ built |
| L2 | Better tools | web search, structured output (Pydantic), tool design | tool descriptions, JSON schema, structured outputs, idempotent tools | ✅ built |
| L3 | Memory | context trimming + summaries, long-term SQLite application tracker | context window, short vs long-term memory, compaction | ✅ built |
| L4 | RAG | chunk + embed my notes / past JDs, vector search tool | chunking, embeddings, hybrid search, reranking, agentic RAG | ✅ built |
| L5 | Workflow patterns | chaining, routing, parallel, orchestrator-workers, evaluator-optimizer | when workflow vs agent, planning | ⏳ |
| L6 | Harness | tracing, token/cost budget, retries, guardrails, human approval | observability, prompt injection, HITL, least privilege | ⏳ |
| L7 | Evals | golden dataset, LLM-as-judge, regression tests for prompts | offline vs online evals, judge bias, metrics | ⏳ |
| L8 | MCP + multi-agent | expose tools via MCP; researcher / writer / critic agents; simple UI; compare with LangGraph | MCP, multi-agent trade-offs, frameworks | ⏳ |

## Mental model
```
            ┌──────────────────── HARNESS (your code) ────────────────────┐
            │  max_steps · sandbox · errors-as-results · tracing · budget │
            │                                                             │
 task ──►   │   THINK (LLM) ──► ACT (run tools) ──► OBSERVE (append) ──┐  │
            │      ▲                                                   │  │
            │      └────────────────── messages[] ◄────────────────────┘  │
            │   no tool call → DONE                                       │
            └─────────────────────────────────────────────────────────────┘
```
