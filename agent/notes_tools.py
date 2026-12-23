"""
Agentic RAG (Level 4): the model decides WHEN to search the user's notes; our code decides HOW.

    search_notes(query) ──► hybrid search (keyword + vector) ──► LLM rerank ──► top k chunks + sources

Design choices:
- Only `query` and `k` are exposed. Reranking is always on: the model can't judge when it helps.
- The index is built lazily and rebuilt when a note file changes (embeddings are cached on disk).
- Rerank answers are cached for the exact same query + candidates, so a repeated search costs no LLM call.
"""
from __future__ import annotations

import re

from . import job_tools
from .rag import BM25, VectorIndex, gemini_embed, hybrid_search, llm_rerank, load_chunks
from .tools import tool

EMBED = gemini_embed          # replaced by a fake in tests
_state: dict = {"signature": None, "kw": None, "vec": None, "llm": None}
_rerank_cache: dict[tuple, list[str]] = {}


def _notes_dir():
    return job_tools.ROOT / "data" / "notes"


def _get_llm():
    if _state["llm"] is None:
        from .llm import get_llm
        _state["llm"] = get_llm()
    return _state["llm"]


def _index():
    files = sorted(_notes_dir().glob("*.md"))
    signature = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    if signature != _state["signature"]:                      # first use, or a note changed
        chunks = load_chunks(_notes_dir())
        _state["kw"] = BM25(chunks)
        _state["vec"] = VectorIndex(chunks, embed=EMBED, cache_path=job_tools.WRITE_DIR / "embeddings.json") if chunks else None
        _state["signature"] = signature
    return _state["kw"], _state["vec"]


@tool
def search_notes(query: str, k: int = 4) -> str:
    """Search the user's own study notes (data/notes) by meaning and keywords.
    Use it for questions about what the user learned or wrote. Cite the [source > heading] of what you use.

    Args:
        query: what to look for, in plain words, e.g. 'difference between masking and summary'
        k: how many passages to return, 1 to 6
    """
    kw, vec = _index()
    if vec is None:
        return "No notes found in data/notes."
    k = min(max(k, 1), 6)
    candidates = [c for _, c in hybrid_search(query, kw, vec, k=10)]
    key = (re.sub(r"\s+", " ", query.strip().lower()), tuple(c.id for c in candidates))
    if key in _rerank_cache:
        by_id = {c.id: c for c in candidates}
        ranked = [by_id[i] for i in _rerank_cache[key]]
    else:
        ranked = llm_rerank(query, candidates, _get_llm(), top=6)
        _rerank_cache[key] = [c.id for c in ranked]
    return "\n\n".join(f"[{c.id}]\n{c.text}" for c in ranked[:k])
