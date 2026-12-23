# CLAUDE.md — read this first, every session

## What this project is
**Job Copilot**: an AI agent that reads my resume (`data/resume.md`) and a job description,
does a gap analysis, researches the company, and builds my prep plan for AI Engineer roles.

But the REAL goal is **learning**: I'm moving into an agentic AI / GenAI / AI engineering role,
and I'm learning agent engineering by building this one agent from scratch, level by level
(L1 raw loop → L8 MCP + multi-agent). I must be able to explain every line in an interview.

## How you (Claude Code) must work with me — teaching mode
1. **Don't write a new level for me unprompted.** New level code comes from my learning plan
   (docs/ROADMAP.md). If I ask you to build a level, first explain the concept and the design
   in plain words (a small ASCII diagram helps), then write the code in small steps.
2. **Explain while you do.** After any change, tell me in 3–5 lines: what changed, why, and
   which agent concept it teaches.
3. **Run, test, debug freely.** Setting up the env, running tests, reading errors, fixing bugs
   is fine to do directly — then tell me the root cause in one line.
4. **Quiz me sometimes.** At the end of a level, ask me 2–3 interview-style questions.
5. **Language:** reply in English or Roman-script Hinglish. Never Devanagari.
6. **Keep it framework-free until L8.** No LangChain/LangGraph/CrewAI before then — the point
   is to see the internals. Plain Python + the provider SDKs only.

## Safety rules (non-negotiable)
- Never print, log, commit or ask me to paste my API key. It lives only in `.env` (git-ignored).
- Before any `git add`, check `.env` is NOT staged.
- Agent tools stay sandboxed: read only `data/` + `output/`, write only `output/`.
- Ask me before installing new dependencies or deleting files.

## Commands
```bash
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pytest -q                # tests use MockLLM — no API key, no cost
python -m agent.llm                # list model ids my key can use
python main.py                     # default run: resume vs data/sample_jd.md
python main.py --jd <url>          # real job posting
python main.py --task "..."        # any custom task
python main.py --summarize         # compact with an LLM summary instead of masking
python -m agent.rag                # retrieval check: keyword vs vector vs hybrid vs rerank
```

## Architecture (Level 4)
```
main.py ─► run_agent()  (agent/loop.py)
              │  loop: THINK (llm.chat) → ACT (registry.execute) → OBSERVE (append tool msg)
              ├─► agent/memory.py   compact(): smaller view of messages before each call (--summarize = LLM summary)
              ├─► agent/llm.py      neutral message format + AnthropicLLM / OpenAICompatLLM / MockLLM
              └─► agent/tools.py    @tool → JSON schema; ToolRegistry returns errors as text
                     ├─ agent/job_tools.py     list_files, read_file, write_file (sandboxed), fetch_url, web_search
                     ├─ agent/report_tools.py  save_gap_report (Pydantic schema + resume quote check)
                     ├─ agent/tracker_tools.py track_application, list_applications (SQLite, output/copilot.db)
                     └─ agent/notes_tools.py   search_notes → agent/rag.py (BM25 + embeddings, RRF, LLM rerank)
```
Key design decisions (keep them):
- One **neutral message format** inside the agent; translate per provider at the edge.
- Tool errors are **returned to the model**, never raised → self-correction.
- Tool output truncated to 8000 chars → context hygiene.
- Long text comes in pages (`offset`); the result states the exact next call.
- Nested Pydantic schemas are inlined (no `$ref`): real models guessed hidden field names.
- Compaction: `messages` stays the full log; the model gets a view. Task + last 2 steps kept, call/result pairs kept.
- Masking is the default; LLM summary is opt-in (it cost ~5x tokens on our short task).
- Tracker writes are idempotent: UNIQUE(company, role) + upsert.
- RAG: chunk by heading; embeddings cached by hash(model, dims, id, text); hybrid = RRF on ranks; rerank always on, exact cache.
- `data/notes/` is a copy of `docs/notes/` (the agent may only read data/); keep it in sync.
- `max_steps` safety net → no runaway cost.
- `ToolCall.extra` echoes provider fields back (Gemini 3 thought signatures — required!).

## Current provider
Gemini free tier, `gemini-3.5-flash-lite` (`PROVIDER=gemini`). Embeddings: `gemini-embedding-001`. Web search: Tavily.
`gemini-3.8-flash` timed out with tools; `gemini-2.5-flash` is closed to new users. Groq (`openai/gpt-oss-120b`) also works but has no embeddings.
Free tier = rate limits: the OpenAI client retries 429s automatically (max_retries=5).
If a run fails with 429 repeatedly, wait a minute or lower `--max-steps`.

## Progress & conventions
- Learning plan + status: `docs/ROADMAP.md` (update the status column when a level is done)
- Concept notes per level: `docs/notes/Lx-*.md` (add one per level, short, my words)
- Visual learning hub (diagrams): `docs/learning-hub.html` (open in a browser)
- Git: one commit per level, message `Lx: <concept>`, then `git tag level-x`.
