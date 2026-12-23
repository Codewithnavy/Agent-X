"""Level 4 tests: RAG. No API key, zero cost."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.rag import BM25, Chunk, chunk_markdown, tokenize

NOTE = """# L9 notes

## 1. Upsert
UNIQUE(company, role) plus ON CONFLICT DO UPDATE keeps one row.

## 2. Masking
Old tool results become a one-line note.

### Why
It is free and the model can call the tool again.
"""


def test_one_chunk_per_section_with_heading_path():
    chunks = chunk_markdown(NOTE, "L9.md")
    assert [c.heading for c in chunks] == ["L9 notes > 1. Upsert", "L9 notes > 2. Masking", "L9 notes > 2. Masking > Why"]
    assert chunks[0].text.startswith("UNIQUE") and chunks[0].id == "L9.md > L9 notes > 1. Upsert"


def test_long_section_is_split_at_blank_lines_and_nothing_is_lost():
    paragraphs = [f"paragraph {i} " + "word " * 60 for i in range(10)]
    chunks = chunk_markdown("## Big\n" + "\n\n".join(paragraphs), "big.md", max_chars=800)
    assert len(chunks) > 1 and all(len(c.text) <= 800 for c in chunks)
    assert all(c.heading == "Big" for c in chunks)                   # every piece keeps its title
    assert tokenize(" ".join(c.text for c in chunks)) == tokenize(" ".join(paragraphs))


def test_no_empty_chunks_and_text_before_first_heading_is_kept():
    chunks = chunk_markdown("intro line\n\n# A\n\n\n# B\nbody", "x.md")
    assert [(c.heading, c.text) for c in chunks] == [("x.md", "intro line"), ("B", "body")]


def test_bm25_rare_words_win_and_no_match_returns_nothing():
    chunks = [Chunk("a.md", "A", "the agent loop calls the model"),
              Chunk("b.md", "B", "the upsert keeps one row in the table"),
              Chunk("c.md", "C", "the the the the model")]
    index = BM25(chunks)
    assert index.search("upsert row")[0][1].source == "b.md"
    assert index.search("kubernetes") == []
    assert index.search("the model")[0][1].source in {"a.md", "c.md"}


# ---------------- step 2: embeddings + vector search ----------------
import json

from agent.llm import LLMResponse
from agent.rag import VectorIndex, hybrid_search, llm_rerank

TOPICS = {"memory": ["forget", "remember", "ends", "memory"], "dupe": ["duplicate", "unique", "upsert", "row"]}


class FakeEmbedder:
    """Deterministic 'meaning' vectors: one dimension per topic. Counts API calls."""
    def __init__(self):
        self.calls = []

    def __call__(self, texts, kind):
        self.calls.append((len(texts), kind))
        return [[1.0 + sum(w in t.lower() for w in words) for words in TOPICS.values()][:1] +
                [sum(w in t.lower() for w in words) for words in TOPICS.values()] for t in texts]


def test_vector_search_finds_meaning_and_embeds_query_as_query():
    chunks = [Chunk("a.md", "Memory", "short-term memory ends with the run"),
              Chunk("b.md", "Tracker", "UNIQUE plus upsert keeps one row")]
    fake = FakeEmbedder()
    index = VectorIndex(chunks, embed=fake)
    assert index.search("why does my agent forget", k=1)[0][1].source == "a.md"
    assert fake.calls == [(2, "document"), (1, "query")]


def test_cache_embeds_only_new_or_edited_chunks(tmp_path):
    cache = tmp_path / "emb.json"
    chunks = [Chunk("a.md", "A", "memory ends"), Chunk("b.md", "B", "upsert row")]
    assert VectorIndex(chunks, embed=FakeEmbedder(), cache_path=cache).embedded_now == 2
    assert VectorIndex(chunks, embed=FakeEmbedder(), cache_path=cache).embedded_now == 0     # all cached
    edited = [chunks[0], Chunk("b.md", "B", "upsert row, edited")]
    assert VectorIndex(edited, embed=FakeEmbedder(), cache_path=cache).embedded_now == 1     # only the edit
    assert len(json.loads(cache.read_text())) == 2                                           # stale one dropped
    assert VectorIndex(edited, embed=FakeEmbedder(), cache_path=cache, model="other").embedded_now == 2



# ---------------- steps 3-4: hybrid (RRF) + rerank ----------------
class Fixed:
    """Stands in for BM25 / VectorIndex: returns a fixed ranking."""
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k):
        return [(1.0, c) for c in self.chunks[:k]]


def C(name):
    return Chunk(f"{name}.md", name, name)


def test_rrf_prefers_chunks_ranked_well_by_both_methods():
    a, b, c, d = C("a"), C("b"), C("c"), C("d")
    # a is 1st in keyword only, d is 1st in vector only, b is 2nd in both
    result = [ch.source for _, ch in hybrid_search("q", Fixed([a, b, c]), Fixed([d, b, c]), k=4)]
    assert result[0] == "b.md" and set(result) == {"a.md", "b.md", "c.md", "d.md"}


class ReplyLLM:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.seen = reply, error, None

    def chat(self, system, messages, tools):
        self.seen = (messages[0]["content"], tools)
        if self.error:
            raise self.error
        return LLMResponse(self.reply)


def test_rerank_applies_model_order_and_fills_the_rest():
    cands = [C("a"), C("b"), C("c"), C("d")]
    llm = ReplyLLM("Sure: ```json\n[3, 1, 3, 9]\n```")          # duplicate and out-of-range are ignored
    assert [c.source for c in llm_rerank("q", cands, llm, top=4)] == ["c.md", "a.md", "b.md", "d.md"]
    assert llm.seen[1] == [] and "[1] a.md > a" in llm.seen[0]


def test_rerank_falls_back_to_search_order_on_bad_reply_or_error():
    cands = [C("a"), C("b"), C("c")]
    for llm in (ReplyLLM("I think passage two"), ReplyLLM("[]"), ReplyLLM(error=RuntimeError("down"))):
        assert [c.source for c in llm_rerank("q", cands, llm, top=2)] == ["a.md", "b.md"]


# ---------------- step 6: search_notes tool (agentic RAG) ----------------
import pytest

from agent import job_tools, notes_tools
from agent.tools import ToolRegistry


@pytest.fixture
def notes(tmp_path, monkeypatch):
    (tmp_path / "data" / "notes").mkdir(parents=True)
    (tmp_path / "output").mkdir()
    monkeypatch.setattr(job_tools, "ROOT", tmp_path)
    monkeypatch.setattr(job_tools, "WRITE_DIR", tmp_path / "output")
    monkeypatch.setattr(notes_tools, "EMBED", FakeEmbedder())
    monkeypatch.setattr(notes_tools, "_state", {"signature": None, "kw": None, "vec": None, "llm": ReplyLLM("[2, 1]")})
    monkeypatch.setattr(notes_tools, "_rerank_cache", {})
    return tmp_path / "data" / "notes", ToolRegistry([notes_tools.search_notes])


def test_search_notes_returns_reranked_passages_with_sources(notes):
    folder, reg = notes
    (folder / "L3.md").write_text("# L3\n## Idea\nmemory ends with the run\n## Tracker\nupsert keeps one row\n")
    text, is_error = reg.execute("search_notes", {"query": "why does my agent forget", "k": 2})
    assert not is_error and text.startswith("[L3.md > L3 > ")
    assert text.count("[L3.md > L3 > ") == 2
    assert (job_tools.WRITE_DIR / "embeddings.json").exists()        # cache stays inside output/


def test_same_search_twice_uses_the_rerank_cache(notes):
    folder, reg = notes
    (folder / "a.md").write_text("# A\n## One\nmemory ends\n## Two\nupsert row\n")
    llm = notes_tools._state["llm"]
    calls = []
    original = llm.chat
    llm.chat = lambda *a: calls.append(1) or original(*a)
    first = reg.execute("search_notes", {"query": "Memory  ends"})[0]
    assert reg.execute("search_notes", {"query": "memory ends"})[0] == first
    assert len(calls) == 1


def test_edited_note_is_picked_up_and_empty_folder_is_clear(notes):
    folder, reg = notes
    assert reg.execute("search_notes", {"query": "x"})[0] == "No notes found in data/notes."
    (folder / "a.md").write_text("# A\n## One\nold text\n")
    reg.execute("search_notes", {"query": "x"})
    (folder / "a.md").write_text("# A\n## One\nnew text about memory\n")
    assert "new text about memory" in reg.execute("search_notes", {"query": "memory"})[0]
