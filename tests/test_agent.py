"""The agent loop, driven by a scripted fake model so no request leaves the machine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from devpilot import agent, llm
from devpilot.agent import AgentError, finish_tool, run_agent

FINISH = finish_tool("submit_plan", "Submit the plan.", {
    "type": "object", "required": ["plan"], "properties": {"plan": {"type": "array", "items": {"type": "string"}}},
})


def call(name: str, arguments: dict | str, ident: str = "") -> dict:
    text = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {"id": ident or f"call_{name}", "type": "function", "function": {"name": name, "arguments": text}}


def turn(*calls: dict, content: str | None = None) -> dict:
    return {"role": "assistant", "content": content, **({"tool_calls": list(calls)} if calls else {})}


class Model:
    """Replays scripted turns and records what each request contained."""

    def __init__(self, *turns) -> None:
        self.turns, self.requests = list(turns), []

    def __call__(self, api_key, messages, tools, deadline=0, tick=None, usage=None) -> dict:
        self.requests.append({"messages": [dict(m) for m in messages], "tools": [t["function"]["name"] for t in tools]})
        reply = self.turns.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "app.py").write_text("THEMES = ['nord']\n")
    return tmp_path


def install(monkeypatch: pytest.MonkeyPatch, *turns) -> Model:
    model = Model(*turns)
    monkeypatch.setattr(llm, "chat", model)
    return model


def test_the_model_reads_then_finishes_and_tool_results_are_fed_back(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = install(monkeypatch,
        turn(call("read_file", {"path": "app.py"})),
        turn(call("submit_plan", {"plan": ["app.py: add solarized"]})),
    )
    lines: list[str] = []
    answer = run_agent("k", workspace, "system", "task", FINISH, progress=lines.append)
    assert answer == {"plan": ["app.py: add solarized"]}
    tool_reply = model.requests[1]["messages"][-1]
    assert tool_reply["role"] == "tool" and tool_reply["tool_call_id"] == "call_read_file"
    assert "THEMES = ['nord']" in tool_reply["content"]
    assert model.requests[0]["tools"] == ["list_files", "search", "read_file", "submit_plan"]
    assert lines == [" 1/25  read app.py (lines 1–1 of 1)", " 2/25  submit_plan ✓"]


def test_a_rejected_answer_is_explained_and_corrected_in_the_same_conversation(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def check(answer: dict) -> None:
        if not answer["plan"]:
            raise ValueError("the plan has no steps")

    model = install(monkeypatch,
        turn(call("submit_plan", {"plan": []})),
        turn(call("submit_plan", {"plan": ["app.py: change it"]})),
    )
    assert run_agent("k", workspace, "s", "t", FINISH, check=check) == {"plan": ["app.py: change it"]}
    assert model.requests[1]["messages"][-1]["content"].startswith("Rejected: the plan has no steps")


def test_a_text_reply_is_nudged_back_to_tools(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = install(monkeypatch,
        turn(content="I think the theme file is app.py."),
        turn(call("submit_plan", {"plan": ["app.py: x"]})),
    )
    run_agent("k", workspace, "s", "t", FINISH)
    assert "call submit_plan" in model.requests[1]["messages"][-1]["content"]


def test_bad_json_and_unknown_tools_become_messages_for_the_model(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = install(monkeypatch,
        turn(call("read_file", "{not json", "a"), call("delete_file", {"path": "app.py"}, "b")),
        turn(call("submit_plan", {"plan": ["app.py: x"]})),
    )
    run_agent("k", workspace, "s", "t", FINISH)
    replies = {m["tool_call_id"]: m["content"] for m in model.requests[1]["messages"] if m["role"] == "tool"}
    assert replies["a"] == "Error: the arguments were not valid JSON."
    assert replies["b"].startswith("Error: there is no tool named 'delete_file'")
    assert (workspace / "app.py").exists()


def test_at_the_limit_the_model_gets_one_turn_with_only_the_finish_tool(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = install(monkeypatch,
        turn(call("list_files", {})), turn(call("list_files", {})),
        turn(call("submit_plan", {"plan": ["app.py: x"]})),
    )
    assert run_agent("k", workspace, "s", "t", FINISH, max_calls=2) == {"plan": ["app.py: x"]}
    assert model.requests[2]["tools"] == ["submit_plan"]
    assert "tool-call limit" in model.requests[2]["messages"][-1]["content"]


def test_a_model_that_never_finishes_fails_cleanly(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, turn(call("list_files", {})), *[turn(content="still looking")] * agent.FINAL_TURNS)
    with pytest.raises(AgentError, match="did not call submit_plan after 1 tool calls"):
        run_agent("k", workspace, "s", "t", FINISH, max_calls=1)


def test_the_time_budget_ends_the_loop(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, turn(call("list_files", {})))
    with pytest.raises(AgentError, match="No answer within 0s"):
        run_agent("k", workspace, "s", "t", FINISH, budget=0)


def test_a_failed_request_is_retried_but_a_rate_limit_is_not(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, llm.LLMError("OpenAI did not respond within 120s"), turn(call("submit_plan", {"plan": ["a"]})))
    lines: list[str] = []
    assert run_agent("k", workspace, "s", "t", FINISH, progress=lines.append) == {"plan": ["a"]}
    assert lines[0] == "↳ no response; retrying"

    model = install(monkeypatch, llm.RateLimited("quota"), turn(call("submit_plan", {"plan": ["a"]})))
    with pytest.raises(llm.RateLimited):
        run_agent("k", workspace, "s", "t", FINISH)
    assert len(model.requests) == 1


def test_repeated_request_failures_give_up(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, *[llm.LLMError("boom")] * (agent.RETRIES + 1))
    with pytest.raises(AgentError, match="failed 3 times in a row"):
        run_agent("k", workspace, "s", "t", FINISH)


def test_chat_sends_tools_and_returns_the_message(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = []

    def post(request, deadline, **_):
        sent.append(json.loads(request.data))
        return {"choices": [{"message": turn(call("list_files", {}))}]}

    monkeypatch.setattr(llm, "post", post)
    message = llm.chat("k", [{"role": "user", "content": "hi"}], agent.TOOLS)
    assert message["tool_calls"][0]["function"]["name"] == "list_files"
    assert [t["function"]["name"] for t in sent[0]["tools"]] == ["list_files", "search", "read_file"]


def test_chat_treats_an_empty_message_as_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "post", lambda request, deadline, **_: {"choices": [{"message": turn(content="  ")}]})
    with pytest.raises(llm.LLMError, match="empty message"):
        llm.chat("k", [], [])


# Bugs found in review

def test_arguments_sent_as_an_object_are_accepted(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Some OpenRouter backends send arguments as an object rather than a JSON string."""
    object_call = {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": {"path": "app.py"}}}
    model = install(monkeypatch, turn(object_call), turn(call("submit_plan", {"plan": ["x"]})))
    run_agent("k", workspace, "s", "t", FINISH)
    assert "THEMES" in model.requests[1]["messages"][-1]["content"]


def test_arguments_of_another_type_are_reported_not_crashed_on(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    odd = {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": 42}}
    model = install(monkeypatch, turn(odd), turn(call("submit_plan", {"plan": ["x"]})))
    run_agent("k", workspace, "s", "t", FINISH)
    assert model.requests[1]["messages"][-1]["content"].startswith("Error:")


def test_many_calls_in_one_turn_cannot_exceed_the_limit(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ran = []
    monkeypatch.setattr(agent, "run_tool", lambda *a, **k: ran.append(1) or "ok")
    install(monkeypatch,
        turn(*[call("list_files", {}, f"c{n}") for n in range(40)]),
        turn(call("submit_plan", {"plan": ["x"]})),
    )
    run_agent("k", workspace, "s", "t", FINISH, max_calls=5)
    assert len(ran) == 5


def test_a_finish_call_past_the_limit_is_still_accepted(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent, "run_tool", lambda *a, **k: "ok")
    install(monkeypatch, turn(call("list_files", {}, "a"), call("list_files", {}, "b"), call("submit_plan", {"plan": ["x"]})))
    assert run_agent("k", workspace, "s", "t", FINISH, max_calls=1) == {"plan": ["x"]}


def test_other_tools_do_not_run_on_the_finish_only_turn(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ran = []
    monkeypatch.setattr(agent, "run_tool", lambda *a, **k: ran.append(1) or "ok")
    install(monkeypatch, turn(call("list_files", {}, "a")), *[turn(call("list_files", {}, "b"))] * agent.FINAL_TURNS)
    with pytest.raises(AgentError, match="did not call submit_plan"):
        run_agent("k", workspace, "s", "t", FINISH, max_calls=1)
    assert len(ran) == 1


def test_retries_stay_inside_the_time_budget(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(agent.time, "monotonic", lambda: now[0])
    deadlines = []

    def slow_failure(api_key, messages, tools, deadline=0, tick=None, usage=None):
        deadlines.append(deadline)
        now[0] += deadline
        raise llm.LLMError("OpenAI did not respond")

    monkeypatch.setattr(llm, "chat", slow_failure)
    with pytest.raises(AgentError, match="No answer within 100s"):
        run_agent("k", workspace, "s", "t", FINISH, budget=100)
    assert sum(deadlines) <= 100


def test_an_empty_tool_call_list_is_not_sent_back(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = install(monkeypatch,
        {"role": "assistant", "content": "thinking", "tool_calls": []},
        turn(call("submit_plan", {"plan": ["x"]})),
    )
    run_agent("k", workspace, "s", "t", FINISH)
    assert all(m.get("tool_calls") != [] for m in model.requests[1]["messages"])


def test_a_check_that_hits_a_missing_key_tells_the_model(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def check(answer: dict) -> None:
        if not answer["plan"]:
            raise ValueError("empty")

    model = install(monkeypatch, turn(call("submit_plan", {"steps": ["x"]})), turn(call("submit_plan", {"plan": ["x"]})))
    assert run_agent("k", workspace, "s", "t", FINISH, check=check) == {"plan": ["x"]}
    assert "plan" in model.requests[1]["messages"][-1]["content"]


def test_the_loop_only_runs_tools_it_offered(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Planning offers only the read-only tools; naming an edit tool must not reach its handler."""
    model = install(monkeypatch,
        turn(call("create_file", {"path": "new.py", "content": "x"})),
        turn(call("submit_plan", {"plan": ["x"]})),
    )
    run_agent("k", workspace, "s", "t", FINISH)
    assert model.requests[1]["messages"][-1]["content"].startswith("Error: there is no tool named 'create_file'")
    assert not (workspace / "new.py").exists()


def test_a_rejected_answer_on_the_final_turn_gets_another_try(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def check(answer: dict) -> None:
        if answer["plan"] == ["bad"]:
            raise ValueError("bad step")

    install(monkeypatch,
        turn(call("list_files", {})),
        turn(call("submit_plan", {"plan": ["bad"]})),
        turn(call("submit_plan", {"plan": ["good"]})),
    )
    assert run_agent("k", workspace, "s", "t", FINISH, check=check, max_calls=1) == {"plan": ["good"]}


def test_final_turns_are_limited(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, turn(call("list_files", {})), *[turn(call("submit_plan", {"plan": ["bad"]}))] * agent.FINAL_TURNS)
    with pytest.raises(AgentError, match="final submit_plan call was rejected: Rejected: always"):
        run_agent("k", workspace, "s", "t", FINISH, check=lambda a: (_ for _ in ()).throw(ValueError("always")),
                  max_calls=1)


def test_progress_marks_rejections_unreadable_calls_and_skipped_calls(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def check(answer: dict) -> None:
        if answer["plan"] == ["bad"]:
            raise ValueError("the plan has no real steps")

    install(monkeypatch,
        turn(call("read_file", "{oops", "a")),
        turn(call("submit_plan", {"plan": ["bad"]}, "b")),
        turn(call("list_files", {}, "c"), call("list_files", {}, "d"), call("list_files", {}, "e")),
        turn(call("submit_plan", {"plan": ["good"]}, "f")),
    )
    lines: list[str] = []
    run_agent("k", workspace, "s", "t", FINISH, check=check, max_calls=4, progress=lines.append)
    assert lines[0] == "  1/4  read_file ✗ unreadable arguments"
    assert lines[1] == "  2/4  submit_plan ✗ the plan has no real steps"
    assert lines[2].startswith("  3/4  listed the repository") and lines[3].startswith("  4/4  listed")
    assert lines[4] == "skipped 1 call: the tool-call limit is reached"
    assert lines[5] == "final  submit_plan ✓"
    assert {line[5:7] for line in [*lines[:4], lines[5]]} == {"  "}, "step labels all end in one column"


def test_a_tool_name_that_is_not_text_does_not_crash_the_loop(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    odd = {"id": "a", "type": "function", "function": {"name": ["read_file"], "arguments": "{}"}}
    model = install(monkeypatch, turn(odd), turn(call("submit_plan", {"plan": ["x"]})))
    run_agent("k", workspace, "s", "t", FINISH)
    assert model.requests[1]["messages"][-1]["content"].startswith("Error: there is no tool named")


def test_a_progress_line_that_fails_to_render_does_not_stop_the_run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent, "describe", lambda *a: (_ for _ in ()).throw(ValueError("boom")))
    install(monkeypatch, turn(call("list_files", {})), turn(call("submit_plan", {"plan": ["x"]})))
    lines: list[str] = []
    assert run_agent("k", workspace, "s", "t", FINISH, progress=lines.append) == {"plan": ["x"]}
    assert lines[0].endswith("list_files")


def test_step_numbers_line_up_with_the_final_label_for_small_limits(
    workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, turn(call("list_files", {})), turn(call("submit_plan", {"plan": ["x"]})))
    lines: list[str] = []
    run_agent("k", workspace, "s", "t", FINISH, max_calls=1, progress=lines.append)
    assert lines[0][:5] == "  1/1" and lines[-1][:5] == "final"
    assert lines[0][5:7] == lines[-1][5:7] == "  ", "step labels end in one column"
