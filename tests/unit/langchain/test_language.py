from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langchain.agents.middleware import AgentState
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.runtime import Runtime
from pydantic import Field

from llmguard.langchain.language import (
    LANGUAGE_PROMPT,
    NON_ENGLISH_MESSAGE,
    EnglishGuardrailMiddleware,
    _is_yes,
)


class StubModel(BaseChatModel):
    r"""Answer with a fixed text, and record the prompts."""

    answer: str = "YES"
    calls: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs  # unused
        self.calls.append(f"sync:{messages[-1].text}")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.answer))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs  # unused
        self.calls.append(f"async:{messages[-1].text}")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.answer))])


class FailingModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "failing"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs  # unused
        msg = f"model failed on {messages[-1].text}"
        raise RuntimeError(msg)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs  # unused
        msg = f"model failed on {messages[-1].text}"
        raise RuntimeError(msg)


RUNTIME = Runtime()
BLOCKED = {"messages": [AIMessage(NON_ENGLISH_MESSAGE)], "jump_to": "end"}


def make_state(*messages: AnyMessage) -> AgentState:
    return AgentState(messages=list(messages))


##############################
#     Tests for _is_yes      #
##############################


@pytest.mark.parametrize("answer", ["YES", "yes", " Yes.\n", "YES, it is English"])
def test_is_yes_true(answer: str) -> None:
    assert _is_yes(answer)


@pytest.mark.parametrize("answer", ["NO", "no", "", "Maybe", "It is YES"])
def test_is_yes_false(answer: str) -> None:
    assert not _is_yes(answer)


#############################################
#     Tests for EnglishGuardrailMiddleware  #
#############################################


def test_init_defaults() -> None:
    model = StubModel()
    middleware = EnglishGuardrailMiddleware(model)
    assert middleware.model is model
    assert middleware.blocked_message == NON_ENGLISH_MESSAGE


def test_init_custom_blocked_message() -> None:
    middleware = EnglishGuardrailMiddleware(StubModel(), blocked_message="No.")
    assert middleware.blocked_message == "No."


def test_before_agent_allows_english() -> None:
    result = EnglishGuardrailMiddleware(StubModel(answer="YES")).before_agent(
        make_state(HumanMessage("hello")), runtime=RUNTIME
    )
    assert result is None


def test_before_agent_blocks_non_english() -> None:
    result = EnglishGuardrailMiddleware(StubModel(answer="NO")).before_agent(
        make_state(HumanMessage("bonjour")), runtime=RUNTIME
    )
    assert result == BLOCKED


def test_before_agent_blocks_unclear_answer() -> None:
    result = EnglishGuardrailMiddleware(StubModel(answer="I am not sure")).before_agent(
        make_state(HumanMessage("hello")), runtime=RUNTIME
    )
    assert result == BLOCKED


def test_before_agent_custom_blocked_message() -> None:
    result = EnglishGuardrailMiddleware(StubModel(answer="NO"), blocked_message="No.").before_agent(
        make_state(HumanMessage("bonjour")), runtime=RUNTIME
    )
    assert result == {"messages": [AIMessage("No.")], "jump_to": "end"}


def test_before_agent_prompts_model_with_message() -> None:
    model = StubModel()
    EnglishGuardrailMiddleware(model).before_agent(
        make_state(HumanMessage("hello")), runtime=RUNTIME
    )
    assert model.calls == [f"sync:{LANGUAGE_PROMPT.format(text='hello')}"]


def test_before_agent_skips_model_for_non_user_message() -> None:
    model = StubModel()
    EnglishGuardrailMiddleware(model).before_agent(
        make_state(HumanMessage("bonjour"), AIMessage("salut")), runtime=RUNTIME
    )
    assert model.calls == []


def test_before_agent_model_error_propagates() -> None:
    middleware = EnglishGuardrailMiddleware(FailingModel())
    with pytest.raises(RuntimeError, match="model failed"):
        middleware.before_agent(make_state(HumanMessage("hello")), runtime=RUNTIME)


def test_abefore_agent_allows_english() -> None:
    result = asyncio.run(
        EnglishGuardrailMiddleware(StubModel(answer="YES")).abefore_agent(
            make_state(HumanMessage("hello")), runtime=RUNTIME
        )
    )
    assert result is None


def test_abefore_agent_blocks_non_english() -> None:
    result = asyncio.run(
        EnglishGuardrailMiddleware(StubModel(answer="NO")).abefore_agent(
            make_state(HumanMessage("bonjour")), runtime=RUNTIME
        )
    )
    assert result == BLOCKED


def test_abefore_agent_uses_async_model() -> None:
    model = StubModel()
    asyncio.run(
        EnglishGuardrailMiddleware(model).abefore_agent(
            make_state(HumanMessage("hello")), runtime=RUNTIME
        )
    )
    assert model.calls == [f"async:{LANGUAGE_PROMPT.format(text='hello')}"]


def test_abefore_agent_skips_model_for_non_user_message() -> None:
    model = StubModel()
    asyncio.run(
        EnglishGuardrailMiddleware(model).abefore_agent(
            make_state(AIMessage("salut")), runtime=RUNTIME
        )
    )
    assert model.calls == []


def test_abefore_agent_model_error_propagates() -> None:
    middleware = EnglishGuardrailMiddleware(FailingModel())
    with pytest.raises(RuntimeError, match="model failed"):
        asyncio.run(middleware.abefore_agent(make_state(HumanMessage("hello")), runtime=RUNTIME))
