"""Level 2 tests: structured output. No API key, zero cost."""
import copy
import sys
from pathlib import Path

import httpx
import openai
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import job_tools, report_tools
from agent.llm import LLMResponse, MockLLM, OpenAICompatLLM, ToolCall
from agent.loop import run_agent
from agent.tools import ToolRegistry

RESUME = "- Built REST APIs in Python (FastAPI) serving 2M requests/day\n- Docker for local dev\n"
GOOD = {
    "fit_score": 6, "fit_reason": "Strong backend, new to agents",
    "requirements": [
        {"requirement": "Python in production", "status": "match", "evidence": "Built REST APIs in Python (FastAPI)"},
        {"requirement": "MCP", "status": "gap"},
    ],
    "learning_plan": [{"goal": f"g{i}", "activity": "a"} for i in range(7)],
    "bullet_rewrites": [{"original": "Docker for local dev", "rewrite": "Used Docker for local development"}] * 3,
}


@pytest.fixture
def reg(tmp_path, monkeypatch):
    """Use temp files so tests never touch the real resume or report."""
    (tmp_path / "resume.md").write_text(RESUME, encoding="utf-8")
    monkeypatch.setattr(report_tools, "RESUME", tmp_path / "resume.md")
    monkeypatch.setattr(report_tools, "WRITE_DIR", tmp_path)
    return ToolRegistry([report_tools.save_gap_report])


def changed(**kw):
    return {**copy.deepcopy(GOOD), **kw}


def test_valid_report_is_saved_and_idempotent(reg, tmp_path):
    assert reg.execute("save_gap_report", GOOD)[1] is False
    first = (tmp_path / "gap_report.md").read_text(encoding="utf-8")
    reg.execute("save_gap_report", GOOD)
    assert (tmp_path / "gap_report.md").read_text(encoding="utf-8") == first
    assert "6/10" in first and "1. MCP" in first


@pytest.mark.parametrize("args, expected", [
    (changed(fit_score=15), "fit_score"),
    (changed(learning_plan=GOOD["learning_plan"][:3]), "learning_plan"),
    (changed(requirements=[{"requirement": "RAG", "status": "match"}]), "requirements.0"),
    ({}, "fit_reason"),
])
def test_wrong_shape_is_rejected_with_field_name(reg, tmp_path, args, expected):
    text, is_error = reg.execute("save_gap_report", args)
    assert is_error and expected in text
    assert not (tmp_path / "gap_report.md").exists()


def test_invented_evidence_is_rejected(reg, tmp_path):
    fake = [{"requirement": "Vector DB", "status": "match", "evidence": "Ran Pinecone in production"}]
    text, is_error = reg.execute("save_gap_report", changed(requirements=fake))
    assert is_error and "Ran Pinecone in production" in text
    assert not (tmp_path / "gap_report.md").exists()


def test_quote_check_ignores_formatting_only(reg):
    same = [{"requirement": "Python", "status": "match", "evidence": "**built rest\u202fAPIs** in Python (FastAPI)"}]
    assert reg.execute("save_gap_report", changed(requirements=same))[1] is False


def test_agent_recovers_from_validation_error(reg, tmp_path):
    llm = MockLLM([
        LLMResponse("", [ToolCall("1", "save_gap_report", changed(fit_score=15))]),
        LLMResponse("", [ToolCall("2", "save_gap_report", GOOD)]),
        LLMResponse("Done."),
    ])
    r = run_agent("x", llm, reg, verbose=False)
    assert [m["is_error"] for m in r.messages if m["role"] == "tool"] == [True, False]
    assert (tmp_path / "gap_report.md").exists()


def test_nested_schema_has_no_refs(reg):
    """Regression: the real model could not see fields behind $ref and guessed 'rewritten' for 'rewrite'."""
    params = reg.schemas()[0]["parameters"]
    assert "$ref" not in str(params) and "$defs" not in str(params)
    assert set(params["properties"]["bullet_rewrites"]["items"]["properties"]) == {"original", "rewrite"}


def bad_request(body):
    resp = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))
    return openai.BadRequestError("bad request", response=resp, body=body)


def llm_that_raises(monkeypatch, error):
    monkeypatch.setenv("LLM_API_KEY", "test")
    llm = OpenAICompatLLM("groq", "test-model")

    def create(**kwargs):
        raise error
    monkeypatch.setattr(llm.client.chat.completions, "create", create)
    return llm


def test_provider_rejected_tool_call_is_fed_back(reg, monkeypatch):
    """Groq answers 400 when the model writes a bad tool call. The loop must report it, not crash."""
    err = bad_request({"code": "tool_use_failed", "message": "Failed to parse tool call arguments as JSON",
                       "failed_generation": '{"name": "save_gap_report", "arguments": {"fit_'})
    r = run_agent("x", llm_that_raises(monkeypatch, err), reg, max_steps=2, verbose=False)
    tool_msgs = [m for m in r.messages if m["role"] == "tool"]
    assert r.stopped_reason == "max_steps" and len(tool_msgs) == 2      # still bounded by max_steps
    assert tool_msgs[0]["name"] == "save_gap_report" and tool_msgs[0]["is_error"]
    assert "Failed to parse" in tool_msgs[0]["content"]


def test_other_bad_requests_still_raise(reg, monkeypatch):
    err = bad_request({"code": "context_length_exceeded", "message": "too long"})
    with pytest.raises(openai.BadRequestError):
        run_agent("x", llm_that_raises(monkeypatch, err), reg, verbose=False)


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Point the file tools at a temp project."""
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(job_tools, "ROOT", tmp_path)
    monkeypatch.setattr(job_tools, "READ_DIRS", [tmp_path / "data"])
    return tmp_path / "data", ToolRegistry(job_tools.ALL_TOOLS)


def test_long_file_can_be_read_completely_by_following_the_notes(files):
    data, reg = files
    text = "".join(f"line {i}\n" for i in range(2500))
    (data / "long.md").write_text(text, encoding="utf-8")
    got, offset = "", 0
    for _ in range(10):
        page, is_error = reg.execute("read_file", {"path": "data/long.md", "offset": offset})
        assert not is_error and "[truncated" not in page         # the registry must not cut our note
        body, _, note = page.partition("\n...[chars ")
        if not note:
            assert page.endswith("\n...[end of text, nothing more to read]")
            got += page.rpartition("\n...[end of text")[0]
            break
        got += body
        offset = int(note.split("offset=")[1].rstrip("]"))
    assert got == text


def test_short_file_has_no_note_and_bad_offset_is_an_error(files):
    data, reg = files
    (data / "short.md").write_text("hello", encoding="utf-8")
    assert reg.execute("read_file", {"path": "data/short.md"}) == ("hello", False)
    for bad in (-1, 5, 999):
        text, is_error = reg.execute("read_file", {"path": "data/short.md", "offset": bad})
        assert is_error and "out of range" in text


def test_fetch_url_pages(monkeypatch):
    html = "<p>" + "word " * 2000 + "</p><p>THE END</p>"
    monkeypatch.setattr(httpx, "get", lambda url, **k: httpx.Response(200, text=html, request=httpx.Request("GET", url)))
    reg = ToolRegistry(job_tools.ALL_TOOLS)
    first, _ = reg.execute("fetch_url", {"url": "https://example.test"})
    assert "offset=7500" in first and "THE END" not in first
    assert "THE END" in reg.execute("fetch_url", {"url": "https://example.test", "offset": 7500})[0]


def fake_search(monkeypatch, status=200, results=()):
    sent = {}

    def post(url, **kw):
        sent.update(kw)
        return httpx.Response(status, json={"results": list(results)}, request=httpx.Request("POST", url))
    monkeypatch.setenv("TAVILY_API_KEY", "secret-key")
    monkeypatch.setattr(httpx, "post", post)
    return sent, ToolRegistry(job_tools.ALL_TOOLS)


def test_web_search_returns_short_snippets_with_full_urls(monkeypatch):
    url = "https://example.test/a/very/long/path?x=1"
    sent, reg = fake_search(monkeypatch, results=[{"title": "T", "url": url, "content": "word " * 1000}])
    text, is_error = reg.execute("web_search", {"query": "q", "max_results": 50})
    assert not is_error and url in text and len(text) < 450
    assert sent["json"]["max_results"] == 8          # capped, whatever the model asks for


def test_web_search_failures_are_clear_and_never_leak_the_key(monkeypatch):
    _, reg = fake_search(monkeypatch)
    assert "No results" in reg.execute("web_search", {"query": "q"})[0]
    _, reg = fake_search(monkeypatch, status=401)
    text, is_error = reg.execute("web_search", {"query": "q"})
    assert is_error and "401" in text and "secret-key" not in text
    monkeypatch.delenv("TAVILY_API_KEY")
    text, is_error = reg.execute("web_search", {"query": "q"})
    assert is_error and "not configured" in text
