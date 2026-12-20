# L2 — Better tools (notes)

## 1. The idea
The model sees only a tool's name, description, schema and result text. All four are part of the prompt.
Better tools make a better agent without changing the loop's logic.

## 2. What was added
| Problem in L1 | Fix in L2 |
|---|---|
| Free-text report: missed the MCP gap, invented details | `save_gap_report`: Pydantic schema + quote check |
| Text after 8000 chars was unreachable | `offset` in `read_file` and `fetch_url` |
| Had to know the URL already | `web_search` |

## 3. Things to remember
- **Two layers of checking:** Pydantic checks shape (score 0-10, 7 days); our code checks facts (quote is in the resume).
- **A correct schema can still hold a false claim.** A real quote may not support the claim. That needs an LLM judge (L7).
- **Validation errors go back to the model** with the field name, so it fixes the next call.
- **Pagination:** say how much was returned, the total, the exact next call, and clearly mark the end.
- **Search, then fetch:** search returns title + full URL + short snippet; the model opens only the useful page.
- **Idempotent tool:** calling it twice gives the same result (overwrite a file). Sending an email is not idempotent.

## 4. Bugs only the real model found
1. Nested Pydantic models become `$ref` pointers. The model could not see the field names and guessed. Fix: inline them.
2. Groq validates tool calls itself and answers HTTP 400. That crashed the run. Fix: turn it into a tool error in `llm.py`.
3. With no end marker, the model read the last page again. Fix: `[end of text, nothing more to read]`.

Lesson: mock tests prove the harness works, not that a real model understands the tools. Do both.

## 5. Checkpoint questions
1. What does Pydantic catch, and what does it miss?
2. Why does `web_search` return snippets instead of full pages?
3. What makes a tool idempotent, and why does that matter when calls are retried?
