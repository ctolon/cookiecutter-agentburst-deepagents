"""Parts of an agent that ask a second model: one that judges tool calls, and one that chooses the model of each answer."""

from __future__ import annotations

import os
from typing import Any

import pytest

from agentburst.adapters.llm.fake import ScriptedChatModel
from agentburst.domain.models import new_id
from langchain_core.messages import AIMessage
from tests.conftest import EMAIL, Client, running
from tests.integration.test_api import make_agent
from tests.integration.test_runs import SEND, resume, sent

TWO = {"llm": {"models": {name: {"provider": "fake", "model": name, "external": True} for name in ("default", "small", "strong")}}}


@pytest.fixture(scope="module")
async def api(make_settings: Any) -> Any:
    async with running(make_settings(**TWO)) as client:
        yield client


@pytest.fixture
def second(monkeypatch: pytest.MonkeyPatch) -> Any:
    """What the second model decides, and what it was sent."""
    asked, reply = list[str](), ScriptedChatModel._reply
    given: dict[str, Any] = {"asked": asked, "answer": "no"}

    def instead(self: Any, messages: Any, tools: Any, forced: bool) -> Any:
        if not any(t["name"] == "decide" for t in tools):
            return reply(self, messages, tools, forced)
        asked.append(" ".join(str(m.text) for m in messages))
        args = {"answer": given["answer"], "confidence": 1.0}
        return AIMessage("", tool_calls=[{"name": "decide", "args": args, "id": f"call_{new_id()}", "type": "tool_call"}])

    monkeypatch.setattr(ScriptedChatModel, "_reply", instead)
    return given


async def test_a_second_model_blocks_a_call(api: Client, user: str, second: Any) -> None:
    agent = await make_agent(api, tools=["hello_world"], judge_calls=["hello_world"], judge_model="small")
    plain = await api.ask(api.as_(user), f"hello world to {EMAIL}", (await make_agent(api, tools=["hello_world"]))["slug"])
    run = await api.ask(api.as_(user), "hello world to Ada", agent["slug"])
    assert run["status"] == "succeeded" and "Hello," in run["output"], run
    assert run["usage"]["model_calls"] == plain["usage"]["model_calls"] + 1  # it counts for the limits
    second["answer"] = "yes"
    run = await api.ask(api.as_(user), f"hello world to {EMAIL}", agent["slug"])
    assert "Hello," not in (run["output"] or ""), run
    assert len(second["asked"]) >= 2 and EMAIL not in str(second["asked"])


async def test_a_judge_for_a_tool_that_does_not_exist_is_refused(api: Client) -> None:
    body = {"slug": "x-judge", "name": "x", "config": {"system_prompt": "x", "tools": ["hello_world"], "judge_calls": ["helo_world"]}}
    refused = await api.http.post("/v1/agents", headers=api.admin, json=body)
    assert refused.status_code == 422 and "helo_world" in refused.text


async def test_the_limit_of_an_answer_holds_for_the_second_model(make_settings: Any, user: str, second: Any) -> None:
    async with running(make_settings(quota={"tokens_per_run": 5200}, **TWO)) as api:
        text = "hello world to Ada " + "word " * 1300
        alone = await make_agent(api, tools=["hello_world"])
        judged = await make_agent(api, tools=["hello_world"], judge_calls=["hello_world"], judge_model="small", judge_question="word " * 390)
        assert (await api.ask(api.as_(user), text, alone["slug"]))["status"] == "succeeded"
        run = await api.ask(api.as_(user), text, judged["slug"])
        assert run["usage"]["input_tokens"] + run["usage"]["output_tokens"] <= 5200, run
        if os.environ.get("TEST_WORKFLOWS"):  # there the refused request may only cost the call that was to be judged
            assert "Hello, Ada" not in (run["output"] or ""), run
        else:
            assert run["status"] == "failed" and run["error"]["code"] == "quota_exceeded", run


async def test_a_router_takes_the_model_that_fits(api: Client, user: str, second: Any) -> None:
    agent = await make_agent(api, routes={"small": "simple questions", "strong": "hard questions"})
    second["answer"] = "strong"
    run = await api.ask(api.as_(user), "prove it", agent["slug"])
    assert run["status"] == "succeeded" and run["usage"]["model_calls"] == 2, run
    assert "hard questions" in second["asked"][0]


async def test_the_user_is_still_asked(api: Client, user: str, second: Any) -> None:
    agent = await make_agent(api, tools=["send_message"], judge_calls=["send_message"], judge_model="small", routes={"small": "a", "strong": "b"})
    second["answer"] = "small"
    run = await api.ask(api.as_(user), SEND, agent["slug"])
    assert run["status"] == "interrupted" and sent(api, user) == 0, run
    second["answer"] = "no"
    assert (await resume(api, user, run)).json()["status"] in ("succeeded", "failed")
