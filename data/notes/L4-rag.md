# L4 — RAG (notes)

## 1. The idea
The model never read my notes. RAG first finds the right PIECES, then gives only those to the model.
Two parts: **retrieval** (find the chunk) and **generation** (answer from it, with a source).

```
notes/*.md ─chunk by heading─► chunks ─► BM25 index + Gemini embeddings (cached)
question ─► keyword + vector ─► RRF (hybrid) ─► top 10 ─► LLM rerank ─► top k + [source > heading]
```

## 2. Pieces (`agent/rag.py`, `agent/notes_tools.py`)
- **Chunking:** one chunk per markdown section, split at ~800 chars, heading kept with every piece.
  Too big = wasted context, answer buried. Too small = a line without context.
- **BM25 (keyword):** exact words. Rare words count more. Strong on names, IDs, error codes.
  Misses synonyms: "duplicate" ≠ "duplicates", "forgets" ≠ "run ends".
- **Embeddings (vector):** `gemini-embedding-001`, 768 dims, cosine similarity. Matches meaning.
- **Cache:** key = hash(model, dims, chunk id, text). Edit a note → only that chunk is re-embedded.
  New model → everything again. The query is embedded on every search.
- **Hybrid (RRF):** score = Σ 1/(60 + rank). Uses ranks, because BM25 (0-7) and cosine (0.5-0.7) scales differ.
- **LLM rerank:** reads the question with each candidate. Costs one extra LLM call per search.
  Bad reply or error → keep the hybrid order.
- **Agentic RAG:** the model decides WHEN to call `search_notes`; our code decides HOW (rerank always on).
- **Exact cache** for rerank answers: same query + same candidates → no LLM call.
  (A semantic cache would also match similar queries, but can return the answer to a different question.)

## 3. Experiment: 7 questions on my 14 note chunks (one run, questions chosen by us)
| Method | hit@1 | hit@4 |
|---|---|---|
| Keyword | 5 | 6 |
| Vector | 5 | 6 |
| Hybrid | 5 | 6 |
| Hybrid + rerank | 6 | 7 |

"My agent forgets everything" → best chunk (a table): keyword 9th, vector 7th, hybrid 6th, rerank **1st**.
Hybrid did not win on its own here: the notes are small and share words with the questions.

## 4. Things to remember
- Measure retrieval with a small golden set (`python -m agent.rag`), don't guess. (Evals: L7.)
- `data/notes/` is a copy of `docs/notes/`: update it when the notes change.
- My weak spots: say what the cache key is made of; reranking ADDS a call, it doesn't save one.

## 5. Checkpoint questions
1. Keyword vs vector search: one example where each wins.
2. What does reranking do that hybrid search can't, and what does it cost?
3. What is the embedding cache key, and when must embeddings be rebuilt?
