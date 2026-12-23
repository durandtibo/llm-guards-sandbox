from __future__ import annotations

import asyncio

import pytest
from langchain.agents.middleware import AgentState
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.runtime import Runtime

from llmguard.langchain.jailbreak import (
    DEFAULT_JAILBREAK_BLOCKED_MESSAGE,
    JailbreakGuardrailMiddleware,
)


class StubDetector:
    r"""Flag the messages that contain ``bad``, and record the calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def detect(self, text: str) -> bool:
        self.calls.append(f"sync:{text}")
        return "bad" in text

    async def adetect(self, text: str) -> bool:
        self.calls.append(f"async:{text}")
        return "bad" in text


class FailingDetector:
    def detect(self, text: str) -> bool:
        msg = f"detector failed on {text}"
        raise RuntimeError(msg)

    async def adetect(self, text: str) -> bool:
        msg = f"detector failed on {text}"
        raise RuntimeError(msg)


RUNTIME = Runtime()


def make_state(*messages: AnyMessage) -> AgentState:
    return AgentState(messages=list(messages))


#################################################
#     Tests for JailbreakGuardrailMiddleware    #
#################################################


def test_init_defaults() -> None:
    detector = StubDetector()
    middleware = JailbreakGuardrailMiddleware(detector)
    assert middleware.detector is detector
    assert middleware.blocked_message == DEFAULT_JAILBREAK_BLOCKED_MESSAGE


def test_init_custom_blocked_message() -> None:
    assert (
        JailbreakGuardrailMiddleware(StubDetector(), blocked_message="No.").blocked_message == "No."
    )


def test_before_agent_blocks_jailbreak() -> None:
    result = JailbreakGuardrailMiddleware(StubDetector()).before_agent(
        make_state(HumanMessage("bad")), runtime=RUNTIME
    )
    assert result == {"messages": [AIMessage(DEFAULT_JAILBREAK_BLOCKED_MESSAGE)], "jump_to": "end"}


def test_before_agent_custom_blocked_message() -> None:
    result = JailbreakGuardrailMiddleware(StubDetector(), blocked_message="No.").before_agent(
        make_state(HumanMessage("bad")), runtime=RUNTIME
    )
    assert result == {"messages": [AIMessage("No.")], "jump_to": "end"}


def test_before_agent_allows_safe_message() -> None:
    result = JailbreakGuardrailMiddleware(StubDetector()).before_agent(
        make_state(HumanMessage("hello")), runtime=RUNTIME
    )
    assert result is None


def test_before_agent_skips_detector_for_non_user_message() -> None:
    detector = StubDetector()
    JailbreakGuardrailMiddleware(detector).before_agent(
        make_state(HumanMessage("bad"), AIMessage("bad")), runtime=RUNTIME
    )
    assert detector.calls == []


def test_before_agent_checks_last_message_only() -> None:
    detector = StubDetector()
    JailbreakGuardrailMiddleware(detector).before_agent(
        make_state(HumanMessage("bad"), AIMessage("ok"), HumanMessage("hello")), runtime=RUNTIME
    )
    assert detector.calls == ["sync:hello"]


def test_before_agent_detector_error_propagates() -> None:
    middleware = JailbreakGuardrailMiddleware(FailingDetector())
    with pytest.raises(RuntimeError, match="detector failed"):
        middleware.before_agent(make_state(HumanMessage("hello")), runtime=RUNTIME)


def test_abefore_agent_blocks_jailbreak() -> None:
    result = asyncio.run(
        JailbreakGuardrailMiddleware(StubDetector()).abefore_agent(
            make_state(HumanMessage("bad")), runtime=RUNTIME
        )
    )
    assert result == {"messages": [AIMessage(DEFAULT_JAILBREAK_BLOCKED_MESSAGE)], "jump_to": "end"}


def test_abefore_agent_allows_safe_message() -> None:
    result = asyncio.run(
        JailbreakGuardrailMiddleware(StubDetector()).abefore_agent(
            make_state(HumanMessage("hello")), runtime=RUNTIME
        )
    )
    assert result is None


def test_abefore_agent_uses_async_detector() -> None:
    detector = StubDetector()
    asyncio.run(
        JailbreakGuardrailMiddleware(detector).abefore_agent(
            make_state(HumanMessage("hello")), runtime=RUNTIME
        )
    )
    assert detector.calls == ["async:hello"]


def test_abefore_agent_skips_detector_for_non_user_message() -> None:
    detector = StubDetector()
    asyncio.run(
        JailbreakGuardrailMiddleware(detector).abefore_agent(
            make_state(AIMessage("bad")), runtime=RUNTIME
        )
    )
    assert detector.calls == []


def test_abefore_agent_detector_error_propagates() -> None:
    middleware = JailbreakGuardrailMiddleware(FailingDetector())
    with pytest.raises(RuntimeError, match="detector failed"):
        asyncio.run(middleware.abefore_agent(make_state(HumanMessage("hello")), runtime=RUNTIME))
