# L3 — Memory (notes)

## 1. The idea
The LLM is stateless. "Memory" is our code deciding what goes into each call.

| | Where | Ends when | Problem it solves |
|---|---|---|---|
| Short-term | `messages` list (RAM) | the run ends | history grows every step: cost, latency, rate limits |
| Long-term | `output/copilot.db` (SQLite, disk) | the file is deleted | the next run remembers applications |

## 2. Short-term: compaction (`agent/memory.py`)
- `messages` stays the full log. Before each call we send a smaller **view**.
- Always keep `messages[0]` (the task) and the last 2 steps in full.
- A tool call and its result stay together, or the provider rejects the request.
- **Masking (default):** old big results become one line that says how to get them back.
- **Summary (`--summarize`):** an extra LLM call writes a summary of old steps.
- Never accept a "compacted" view that is bigger than the original.

## 3. Experiment (same task, limit 5000 chars, one run each)
| | Masking | Summary |
|---|---|---|
| Steps until report saved | 3 | 8 |
| Input tokens until then | ~4,500 | ~22,000 |
| Quote errors | 0 | 2 |

Why summary lost: it dropped the exact text, so the agent kept re-reading files and repeated a mistake.
Skip summarization for short runs, cheap-to-refetch data, and when exact wording matters.

## 4. Long-term: application tracker (`agent/tracker_tools.py`)
- `track_application` writes, `list_applications` reads. The model calls them when needed (agentic recall).
- `UNIQUE(company, role)` + `INSERT ... ON CONFLICT DO UPDATE` (upsert) = idempotent.
- ⚠️ My weak point: same call 3 times → **1 row** with UNIQUE, **3 rows** with a plain INSERT and no UNIQUE.
- `UNIQUE` stops duplicates; `ON CONFLICT` says what to do instead (update the row).

## 5. Checkpoint questions
1. Where do short-term and long-term memory live, and when does each end?
2. Masking or summary by default, and why? Give a number.
3. Same `track_application` call 3 times: how many rows with and without `UNIQUE`?
