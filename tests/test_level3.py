"""Level 3 tests: short-term memory (compaction). No API key, zero cost."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.llm import AnthropicLLM, LLMResponse, MockLLM, OpenAICompatLLM, ToolCall
from agent.loop import run_agent
from agent.memory import compact, size
from agent.tools import ToolRegistry, tool

BIG = "x" * 2000


def history(n_steps):
    msgs = [{"role": "user", "content": "the task"}]
    for i in range(n_steps):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [ToolCall(f"c{i}", "read_file", {"path": f"f{i}"})]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": BIG, "is_error": False})
    return msgs


def test_small_history_is_sent_unchanged():
    msgs = history(2)
    assert compact(msgs, max_chars=100_000) is msgs


def test_old_results_masked_task_and_recent_steps_kept():
    msgs = history(5)
    before = [dict(m) for m in msgs]
    view = compact(msgs, max_chars=1000, keep_steps=2)
    assert msgs == before                                   # the full log is never changed
    assert view[0] == msgs[0]                               # the task is always kept
    tool_view = [m for m in view if m["role"] == "tool"]
    assert all("removed to save context" in m["content"] for m in tool_view[:3])
    assert '"path": "f0"' in tool_view[0]["content"]       # the note says how to get it back
    assert all(m["content"] == BIG for m in tool_view[3:])  # last 2 steps in full
    assert size(view) < size(msgs) / 2                      # 3 of 5 big results gone


def test_call_and_result_stay_paired_for_both_providers():
    view = compact(history(5), max_chars=1000)
    call_ids = [c.id for m in view if m["role"] == "assistant" for c in m["tool_calls"]]
    result_ids = [m["tool_call_id"] for m in view if m["role"] == "tool"]
    assert call_ids == result_ids
    OpenAICompatLLM.to_provider("sys", view)
    assert len(AnthropicLLM.to_provider(view)) == len(view)


def test_errors_and_big_old_arguments():
    msgs = history(4)
    msgs[2] = {**msgs[2], "content": "ERROR: " + BIG, "is_error": True}
    msgs[3] = {"role": "assistant", "content": "", "tool_calls": [ToolCall("c1", "write_file", {"content": BIG}, {"sig": 1})]}
    view = compact(msgs, max_chars=1000)
    assert view[2]["content"].startswith("ERROR: x")       # errors stay: they explain past mistakes
    old = view[3]["tool_calls"][0]
    assert "_omitted" in old.args and old.extra == {"sig": 1} and old.id == "c1"


def test_loop_sends_compacted_view_but_returns_full_log():
    @tool
    def big() -> str:
        """Return a big result."""
        return BIG
    llm = MockLLM([LLMResponse("", [ToolCall(str(i), "big", {})]) for i in range(5)] + [LLMResponse("done")])
    r = run_agent("task", llm, ToolRegistry([big]), verbose=False, max_context_chars=5000)
    assert r.answer == "done"
    assert size(llm.calls[-1]["messages"]) < 5000 < size(r.messages)
    assert all(m["content"] == BIG for m in r.messages if m["role"] == "tool")


def scripted_run(n_big_steps, summaries, summarize=True, fail=False):
    """Agent calls a big tool n times, then answers. Summary calls are recognised by tools == []."""
    @tool
    def big() -> str:
        """Return a big result."""
        return BIG
    steps = [LLMResponse("", [ToolCall(str(i), "big", {})], {"in": 10, "out": 1}) for i in range(n_big_steps)]
    steps.append(LLMResponse("done", [], {"in": 10, "out": 1}))
    summaries = list(summaries)

    class LLM(MockLLM):
        def chat(self, system, messages, tools):
            if tools == []:
                self.calls.append({"system": system, "messages": messages, "tools": tools})
                if fail:
                    raise RuntimeError("summary service down")
                return LLMResponse(summaries.pop(0), [], {"in": 100, "out": 5})
            return super().chat(system, messages, tools)
    llm = LLM(steps)
    r = run_agent("task", llm, ToolRegistry([big]), verbose=False, max_context_chars=5000, summarize=summarize)
    return r, llm


def test_summary_replaces_old_steps_and_is_updated_incrementally():
    r, llm = scripted_run(5, ["- S1", "- S2", "- S3"])
    assert r.answer == "done"
    summary_calls = [c for c in llm.calls if c["tools"] == []]
    agent_calls = [c for c in llm.calls if c["tools"] != []]
    assert len(summary_calls) == 3                                  # one per newly-old step, not one per call
    assert "Summary so far:\n- S1" in summary_calls[1]["messages"][0]["content"]
    last = agent_calls[-1]["messages"]
    assert last[0]["content"].startswith("task") and "- S3" in last[0]["content"]
    assert len(last) == 1 + 4 and size(last) < 5000                 # task + last 2 steps (call + result each)
    assert r.usage == {"in": 6 * 10 + 3 * 100, "out": 6 + 3 * 5}    # summary tokens are counted


def test_summary_failure_falls_back_to_masking():
    r, llm = scripted_run(5, [], fail=True)
    assert r.answer == "done"
    last = [c for c in llm.calls if c["tools"] != []][-1]["messages"]
    assert any("removed to save context" in m.get("content", "") for m in last)


def test_summarize_off_never_calls_summarizer():
    r, llm = scripted_run(5, [], summarize=False)
    assert r.answer == "done" and all(c["tools"] != [] for c in llm.calls)


def test_summary_that_is_bigger_than_the_history_is_not_used():
    r, llm = scripted_run(5, ["y" * 20000] * 3)
    last = [c for c in llm.calls if c["tools"] != []][-1]["messages"]
    assert "y" * 100 not in last[0]["content"] and size(last) < 5000



# ---------------- long-term memory: SQLite tracker ----------------
import pytest

from agent import tracker_tools


@pytest.fixture
def tracker(tmp_path, monkeypatch):
    monkeypatch.setattr(tracker_tools, "DB_PATH", tmp_path / "copilot.db")
    return ToolRegistry(tracker_tools.TRACKER_TOOLS)


def rows():
    from contextlib import closing
    with closing(tracker_tools._connect()) as db:
        return db.execute("SELECT company, role, status, notes FROM applications").fetchall()


def test_same_application_twice_is_one_row(tracker):
    first, _ = tracker.execute("track_application", {"company": "Sarvam AI", "role": "AI Engineer", "status": "applied", "notes": "referral"})
    again, _ = tracker.execute("track_application", {"company": "sarvam ai ", "role": "AI engineer", "status": "Interview"})
    assert "(new)" in first and "was applied" in again
    assert rows() == [("Sarvam AI", "AI Engineer", "interview", "referral")]    # empty notes keep the old ones


def test_bad_input_is_an_error_and_writes_nothing(tracker):
    text, is_error = tracker.execute("track_application", {"company": "X", "role": "Y", "status": "ghosted"})
    assert is_error and "interested, applied" in text
    assert tracker.execute("track_application", {"company": " ", "role": "Y", "status": "applied"})[1]
    assert rows() == []


def test_list_and_filter(tracker):
    assert "No applications" in tracker.execute("list_applications", {})[0]
    for company, status in [("A", "applied"), ("B", "rejected")]:
        tracker.execute("track_application", {"company": company, "role": "AI Engineer", "status": status})
    everything = tracker.execute("list_applications", {})[0]
    assert "A / AI Engineer: applied" in everything and "B / AI Engineer: rejected" in everything
    assert "B /" not in tracker.execute("list_applications", {"status": "applied"})[0]


def test_memory_survives_between_runs(tracker):
    run_agent("I applied to Sarvam AI", MockLLM([
        LLMResponse("", [ToolCall("1", "track_application", {"company": "Sarvam AI", "role": "AI Engineer", "status": "applied"})]),
        LLMResponse("Tracked."),
    ]), tracker, verbose=False)
    second = run_agent("Where did I apply?", MockLLM([            # new run: fresh messages, same database
        LLMResponse("", [ToolCall("1", "list_applications", {})]),
        LLMResponse("Sarvam AI."),
    ]), tracker, verbose=False)
    assert len(second.messages) == 4 and "Sarvam AI" not in second.messages[0]["content"]
    assert "Sarvam AI / AI Engineer: applied" in second.messages[2]["content"]
