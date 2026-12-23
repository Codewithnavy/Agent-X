"""
RAG (Level 4): find the right PIECES of the user's notes, then give only those to the model.

Step 1 here: CHUNKING + KEYWORD SEARCH (BM25). Pure Python, no API.

    notes/*.md ──chunk by heading──► chunks ──► BM25 index ──► search("query") ──► top k chunks

Why chunks: a whole file wastes context and buries the answer; one line has no context.
A markdown section is a natural unit: it is about ONE thing and has a title.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MAX_CHUNK_CHARS = 800


@dataclass
class Chunk:
    source: str     # file name, e.g. L3-memory.md
    heading: str    # section path, e.g. "L3 — Memory (notes) > 4. Long-term"
    text: str

    @property
    def id(self) -> str:
        return f"{self.source} > {self.heading}"


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split a long section at blank lines (or single lines) so each piece fits."""
    parts, cur = [], ""
    for block in re.split(r"\n\s*\n", text):
        pieces = [block] if len(block) <= max_chars else block.splitlines()
        for p in pieces:
            if cur and len(cur) + len(p) + 2 > max_chars:
                parts.append(cur)
                cur = ""
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        parts.append(cur)
    return parts


def chunk_markdown(text: str, source: str, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    """One chunk per markdown section (# / ## heading), split further if it is too long.
    The heading path is kept with every chunk, so a piece still says what it is about."""
    chunks, path, lines = [], [], []

    def flush():
        body = "\n".join(lines).strip()
        if body:
            for piece in _split_long(body, max_chars):
                chunks.append(Chunk(source, " > ".join(path) or source, piece))
        lines.clear()

    for line in text.splitlines():
        m = re.match(r"(#{1,3})\s+(.*)", line)
        if m:
            flush()
            level = len(m.group(1))
            path = path[:level - 1] + [m.group(2).strip()]
        else:
            lines.append(line)
    flush()
    return chunks


def load_chunks(folder: Path) -> list[Chunk]:
    return [c for f in sorted(folder.glob("*.md")) for c in chunk_markdown(f.read_text(encoding="utf-8"), f.name)]


# --------------------------------------------------------------------------- #
# Keyword search: BM25, the classic search-engine formula.
#   - a word that appears in FEW chunks counts more (IDF): "upsert" beats "the"
#   - repeating a word helps, but less and less (k1)
#   - long chunks don't win just by being long (b)
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokenize(c.heading + " " + c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        df = Counter(word for d in self.docs for word in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def search(self, query: str, k: int = 4) -> list[tuple[float, Chunk]]:
        words = set(tokenize(query))
        scored = []
        for doc, length, chunk in zip(self.docs, self.lengths, self.chunks):
            score = 0.0
            for w in words & doc.keys():
                tf = doc[w]
                score += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            if score > 0:
                scored.append((score, chunk))
        return sorted(scored, key=lambda x: -x[0])[:k]


# --------------------------------------------------------------------------- #
# Step 2: EMBEDDINGS + VECTOR SEARCH
#   embedding = a list of numbers for a text; texts with similar MEANING get similar numbers.
#   We embed every chunk ONCE and cache it by a hash of (model + text): only new or edited
#   chunks are sent to the API. The query is embedded on every search (it is new each time).
# --------------------------------------------------------------------------- #
import hashlib
import json
import os
import time

EMBED_MODEL = "gemini-embedding-001"
EMBED_DIMS = 768        # this model can return shorter vectors: 4x smaller cache, small quality loss
BATCH = 100             # texts per API call


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def gemini_embed(texts: list[str], kind: str) -> list[list[float]]:
    """kind = 'document' (notes we store) or 'query' (the question). The model embeds them
    slightly differently, which makes question -> answer matching better."""
    import httpx
    key = os.getenv("GEMINI_API_KEY") or (os.getenv("LLM_API_KEY") if os.getenv("PROVIDER", "").lower() == "gemini" else None)
    if not key:
        raise RuntimeError("Embeddings need a Gemini key: set GEMINI_API_KEY in .env")
    task = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{EMBED_MODEL}:batchEmbedContents"
    out = []
    for i in range(0, len(texts), BATCH):
        body = {"requests": [{"model": f"models/{EMBED_MODEL}", "content": {"parts": [{"text": t}]},
                              "taskType": task, "outputDimensionality": EMBED_DIMS} for t in texts[i:i + BATCH]]}
        for attempt in range(4):
            r = httpx.post(url, headers={"x-goog-api-key": key}, json=body, timeout=60)
            if r.status_code != 429:
                break
            time.sleep(2 ** attempt * 2)       # rate limited: wait 2, 4, 8 s and retry
        r.raise_for_status()
        out += [e["values"] for e in r.json()["embeddings"]]
    return out


class VectorIndex:
    """Cosine similarity over cached chunk embeddings."""

    def __init__(self, chunks: list[Chunk], embed=gemini_embed, cache_path: Path | None = None,
                 model: str = EMBED_MODEL):
        self.chunks, self.embed = chunks, embed
        cache = {}
        if cache_path and cache_path.exists():
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        keys = [hashlib.sha256(f"{model}|{EMBED_DIMS}|{c.id}|{c.text}".encode()).hexdigest() for c in chunks]
        missing = [i for i, k in enumerate(keys) if k not in cache]
        if missing:
            for i, v in zip(missing, embed([f"{chunks[i].heading}\n{chunks[i].text}" for i in missing], "document")):
                cache[keys[i]] = v
        self.embedded_now = len(missing)       # how many API embeddings this build needed
        self.vectors = [_normalize(cache[k]) for k in keys]
        if cache_path:                         # keep only current chunks: edited/deleted ones drop out
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({k: cache[k] for k in keys}), encoding="utf-8")

    def search(self, query: str, k: int = 4) -> list[tuple[float, Chunk]]:
        q = _normalize(self.embed([query], "query")[0])
        scored = [(sum(a * b for a, b in zip(q, v)), c) for v, c in zip(self.vectors, self.chunks)]
        return sorted(scored, key=lambda x: -x[0])[:k]


# --------------------------------------------------------------------------- #
# Step 3: HYBRID SEARCH with Reciprocal Rank Fusion (RRF)
#   BM25 scores (0..7) and cosine scores (0.5..0.7) are on different scales, so we can't add them.
#   RRF uses only the RANK in each list: score = sum of 1 / (60 + rank).
#   A chunk ranked well by BOTH methods beats one ranked first by only one of them.
# --------------------------------------------------------------------------- #
def hybrid_search(query: str, kw: BM25, vec: VectorIndex, k: int = 4, candidates: int = 10,
                  c: int = 60) -> list[tuple[float, Chunk]]:
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for results in (kw.search(query, candidates), vec.search(query, candidates)):
        for rank, (_, chunk) in enumerate(results, 1):
            scores[chunk.id] = scores.get(chunk.id, 0.0) + 1 / (c + rank)
            by_id[chunk.id] = chunk
    order = sorted(scores, key=lambda i: -scores[i])      # sorted() is stable: ties keep first-seen order
    return [(scores[i], by_id[i]) for i in order[:k]]


# --------------------------------------------------------------------------- #
# Step 4: LLM RERANKING
#   Search is fast but shallow: it compares numbers. A reranker READS the question and each
#   candidate together and orders them. Cost: one extra LLM call per search.
#   If the reply can't be parsed, we keep the hybrid order (never fail the search).
# --------------------------------------------------------------------------- #
RERANK_PROMPT = """You rank passages from a person's study notes by how well they answer a question.
Reply with ONLY a JSON list of passage numbers, best first, for example [3, 1, 2].
Leave out passages that do not help answer the question."""


def llm_rerank(query: str, candidates: list[Chunk], llm, top: int = 4) -> list[Chunk]:
    listing = "\n\n".join(f"[{i}] {c.id}\n{c.text[:600]}" for i, c in enumerate(candidates, 1))
    try:
        resp = llm.chat(RERANK_PROMPT, [{"role": "user", "content": f"Question: {query}\n\nPassages:\n{listing}"}], [])
        m = re.search(r"\[[\d,\s]*\]", resp.text or "")
        picked = [n for n in dict.fromkeys(json.loads(m.group(0)))
                  if isinstance(n, int) and 1 <= n <= len(candidates)] if m else []
    except Exception:
        picked = []
    if not picked:
        return candidates[:top]
    order = [candidates[n - 1] for n in picked] + [c for i, c in enumerate(candidates, 1) if i not in picked]
    return order[:top]


# --------------------------------------------------------------------------- #
# Step 5: does it actually work? A small retrieval check on the real notes.
#   python -m agent.rag     (needs the Gemini key; a first taste of evals, Level 7)
# --------------------------------------------------------------------------- #
GOLDEN = [   # (question, file, heading that best answers it)
    ("my agent forgets everything after it stops", "L3-memory.md", "1. The idea"),
    ("how do I avoid duplicate entries in my tracker", "L3-memory.md", "4. Long-term"),
    ("why should tool failures be sent back to the LLM", "L1-agent-loop.md", "3. Things to remember"),
    ("what did the experiment with summaries show", "L3-memory.md", "3. Experiment"),
    ("when should I use a workflow instead of an agent", "L1-agent-loop.md", "1. Three kinds"),
    ("problems that only showed up with the real model, not in mock tests", "L2-better-tools.md", "4. Bugs"),
    ("how can the model read a very long web page", "L2-better-tools.md", "3. Things to remember"),
]


def _evaluate():
    from dotenv import load_dotenv
    load_dotenv()
    from .llm import get_llm

    chunks = load_chunks(Path(__file__).resolve().parent.parent / "data" / "notes")
    memo: dict[str, list[float]] = {}

    def embed(texts, kind):                 # don't pay twice for the same query in this script
        if kind != "query":
            return gemini_embed(texts, kind)
        if texts[0] not in memo:
            memo[texts[0]] = gemini_embed(texts, kind)[0]
        return [memo[texts[0]]]

    kw = BM25(chunks)
    vec = VectorIndex(chunks, embed=embed, cache_path=Path(__file__).resolve().parent.parent / "output" / "embeddings.json")
    llm = get_llm()

    def rank(found: list[Chunk], source: str, heading: str):
        for i, c in enumerate(found, 1):
            if c.source == source and c.heading.split(" > ")[-1].startswith(heading):
                return i
        return None

    methods = ["keyword", "vector", "hybrid", "hybrid+rerank"]
    table = []
    for q, source, heading in GOLDEN:
        hyb = [c for _, c in hybrid_search(q, kw, vec, k=10)]
        found = {"keyword": [c for _, c in kw.search(q, 10)], "vector": [c for _, c in vec.search(q, 10)],
                 "hybrid": hyb, "hybrid+rerank": llm_rerank(q, hyb, llm, top=10)}
        table.append([rank(found[m], source, heading) for m in methods])
        print(f"{q[:48]:48} " + "  ".join(f"{m}={r or '-'}" for m, r in zip(methods, table[-1])))
    print(f"\n{'method':15} hit@1  hit@4   (out of {len(GOLDEN)})")
    for j, m in enumerate(methods):
        ranks = [row[j] for row in table]
        print(f"{m:15} {sum(r == 1 for r in ranks):5}  {sum(r is not None and r <= 4 for r in ranks):5}")


if __name__ == "__main__":
    _evaluate()
