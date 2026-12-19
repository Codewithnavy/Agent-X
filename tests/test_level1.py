"""Level 1 tests — run the full agent loop with a scripted MockLLM (no API key, zero cost).
Run:  python -m pytest -q   (or)   python tests/test_level1.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.job_tools import ALL_TOOLS, ROOT
from agent.llm import AnthropicLLM, LLMResponse, MockLLM, OpenAICompatLLM, ToolCall
from agent.loop import run_agent
from agent.tools import ToolRegistry


def test_happy_path_parallel_tools_then_write():
    out = ROOT / "output" / "test_report.md"
    out.unlink(missing_ok=True)
    llm = MockLLM([
        LLMResponse("I'll read both files first.", [
            ToolCall("c1", "read_file", {"path": "data/resume.md"}),
            ToolCall("c2", "read_file", {"path": "data/sample_jd.md"}),
        ]),
        LLMResponse("Writing report.", [
            ToolCall("c3", "write_file", {"path": "output/test_report.md", "content": "# Fit 6/10"}),
        ]),
        LLMResponse("Done — saved output/test_report.md"),
    ])
    r = run_agent("gap analysis", llm, ToolRegistry(ALL_TOOLS), verbose=False)
    assert r.answer.startswith("Done")
    assert r.steps == 3 and r.stopped_reason == "done"
    assert out.read_text() == "# Fit 6/10"
    # The 2nd LLM call must have SEEN the resume content (that's the OBSERVE step)
    seen = llm.calls[1]["messages"]
    assert any(m["role"] == "tool" and "FastAPI" in m["content"] for m in seen)
    out.unlink()


def test_errors_are_fed_back_not_raised():
    llm = MockLLM([
        LLMResponse("", [ToolCall("a", "read_file", {"path": "../../etc/passwd"})]),   # sandbox escape
        LLMResponse("", [ToolCall("b", "dance", {})]),                                # unknown tool
        LLMResponse("", [ToolCall("c", "read_file", {"wrong_arg": 1})]),              # bad args
        LLMResponse("Recovered."),
    ])
    r = run_agent("x", llm, ToolRegistry(ALL_TOOLS), verbose=False)
    tool_msgs = [m for m in r.messages if m["role"] == "tool"]
    assert all(m["is_error"] for m in tool_msgs)
    assert "outside the sandbox" in tool_msgs[0]["content"]
    assert "unknown tool" in tool_msgs[1]["content"]
    assert "bad arguments" in tool_msgs[2]["content"]
    assert r.answer == "Recovered."


def test_max_steps_safety_net():
    looping = [LLMResponse("", [ToolCall(str(i), "list_files", {})]) for i in range(50)]
    r = run_agent("x", MockLLM(looping), ToolRegistry(ALL_TOOLS), max_steps=5, verbose=False)
    assert r.stopped_reason == "max_steps" and r.steps == 5


def test_schema_generated_from_type_hints():
    s = {t["name"]: t for t in ToolRegistry(ALL_TOOLS).schemas()}
    assert s["write_file"]["parameters"]["required"] == ["path", "content"]
    assert s["list_files"]["parameters"]["properties"]["directory"]["default"] == "data"
    assert "resume" in s["read_file"]["description"]


def test_provider_message_translation():
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [ToolCall("1", "a", {}), ToolCall("2", "b", {})]},
        {"role": "tool", "tool_call_id": "1", "name": "a", "content": "r1", "is_error": False},
        {"role": "tool", "tool_call_id": "2", "name": "b", "content": "r2", "is_error": True},
    ]
    a = AnthropicLLM.to_provider(msgs)
    assert len(a) == 3 and len(a[2]["content"]) == 2          # parallel results merged into one user msg
    assert a[2]["content"][1]["is_error"] is True
    o = OpenAICompatLLM.to_provider("sys", msgs)
    assert o[0]["role"] == "system" and [m["role"] for m in o[-2:]] == ["tool", "tool"]


def test_gemini_thought_signature_is_echoed_back():
    sig = {"extra_content": {"google": {"thought_signature": "abc123"}}}
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [ToolCall("1", "read_file", {"path": "x"}, sig)]}]
    o = OpenAICompatLLM.to_provider("sys", msgs)
    assert o[2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "abc123"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("✅", name)
