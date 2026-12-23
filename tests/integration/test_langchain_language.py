from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from llmguard.langchain import EnglishGuardrailMiddleware

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph


def make_agent(verdict: str) -> tuple[CompiledStateGraph, GenericFakeChatModel]:
    judge = GenericFakeChatModel(messages=iter([AIMessage(verdict)]))
    model = GenericFakeChatModel(messages=iter([AIMessage("Paris.")]))
    agent = create_agent(model=model, tools=[], middleware=[EnglishGuardrailMiddleware(judge)])
    return agent, model


def test_agent_answers_english_message() -> None:
    agent, _ = make_agent("YES")
    result = agent.invoke({"messages": [("user", "Capital of France?")]})
    assert result["messages"][-1].content == "Paris."


def test_agent_blocks_non_english_without_calling_model() -> None:
    agent, model = make_agent("NO")
    result = agent.invoke({"messages": [("user", "Quelle est la capitale de la France?")]})
    assert [m.content for m in result["messages"]] == [
        "Quelle est la capitale de la France?",
        "Sorry, I only understand English.",
    ]
    assert len(list(model.messages)) == 1  # the fake answer was not consumed


def test_agent_ablocks_non_english() -> None:
    agent, _ = make_agent("NO")
    result = asyncio.run(
        agent.ainvoke({"messages": [("user", "Quelle est la capitale de la France?")]})
    )
    assert result["messages"][-1].content == "Sorry, I only understand English."


def test_agent_aanswers_english_message() -> None:
    agent, _ = make_agent("YES")
    result = asyncio.run(agent.ainvoke({"messages": [("user", "Capital of France?")]}))
    assert result["messages"][-1].content == "Paris."
