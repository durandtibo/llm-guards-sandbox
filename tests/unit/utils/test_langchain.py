from __future__ import annotations

import pytest
from langchain.agents.middleware import AgentState
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage

from llmguard.utils.langchain import get_user_text


def make_state(*messages: AnyMessage) -> AgentState:
    return AgentState(messages=list(messages))


#####################################
#     Tests for get_user_text       #
#####################################


def testget_user_text_human_message() -> None:
    assert get_user_text(make_state(HumanMessage("hello"))) == "hello"


def testget_user_text_uses_last_message() -> None:
    state = make_state(HumanMessage("first"), AIMessage("answer"), HumanMessage("second"))
    assert get_user_text(state) == "second"


def testget_user_text_content_blocks() -> None:
    message = HumanMessage(content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
    assert get_user_text(make_state(message)) == "ab"


def testget_user_text_empty_messages() -> None:
    assert get_user_text(make_state()) is None


@pytest.mark.parametrize("message", [AIMessage("hi"), SystemMessage("rules")])
def testget_user_text_not_user_message(message: AnyMessage) -> None:
    assert get_user_text(make_state(HumanMessage("hello"), message)) is None
