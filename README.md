# Job Copilot — learning agent engineering by building one agent

An AI agent that reads my resume + a job description, finds gaps, and builds a prep plan.
Built level by level, from a raw agent loop (no framework) to an advanced agent.

| Level | Concept | Status |
|---|---|---|
| L1 | Raw agent loop: LLM + tools + loop | ✅ |
| L2 | Better tools, web search, structured output | ✅ |
| L3 | Memory (short + long term) | ✅ |
| L4 | RAG | ✅ |
| L5 | Workflow patterns | ⏳ |
| L6 | Harness: tracing, budget, guardrails, human approval | ⏳ |
| L7 | Evals | ⏳ |
| L8 | MCP + multi-agent | ⏳ |

## Docs
- `CLAUDE.md` — project context + teaching rules for Claude Code
- `docs/ROADMAP.md` — level plan, `docs/notes/` — concept notes, `docs/learning-hub.html` — diagrams

## Setup
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env  -> then add your LLM and Tavily keys
python -m pytest -q                # no API key needed
python -m agent.llm                # list model ids your key can use
python main.py                     # real run -> output/gap_report.md
```

## Structure
```
agent/llm.py        LLM wrapper (Anthropic + OpenAI-compatible + Mock)
agent/tools.py      @tool decorator -> JSON schema, tool registry
agent/job_tools.py  list_files, read_file, write_file (sandboxed), fetch_url, web_search
agent/report_tools.py  save_gap_report: structured output, checked with Pydantic
agent/memory.py     short-term memory: compaction (masking, optional LLM summary)
agent/tracker_tools.py  long-term memory: SQLite application tracker (output/copilot.db)
agent/rag.py        chunking, BM25, Gemini embeddings, hybrid search (RRF), LLM rerank; `python -m agent.rag` = retrieval check
agent/notes_tools.py  search_notes: agentic RAG over data/notes
agent/loop.py       the agent loop: think -> act -> observe
main.py             CLI
tests/              harness tests with a scripted MockLLM
data/               resume + job descriptions (inputs)
output/             reports the agent writes
```
