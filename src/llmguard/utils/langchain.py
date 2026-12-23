r"""Contain utilities shared by the ``langchain`` integrations."""

from __future__ import annotations

__all__ = ["get_user_text"]

from typing import TYPE_CHECKING

from langchain_core.messages import HumanMessage

if TYPE_CHECKING:
    from langchain.agents.middleware import AgentState


def get_user_text(state: AgentState) -> str | None:
    r"""Get the text of the last message if it is a user message.

    Args:
        state: The state of the agent.

    Returns:
        The text of the last message, or ``None`` if there is no
            message or the last message is not a user message.

    Example:
        ```pycon
        >>> from langchain_core.messages import HumanMessage
        >>> from llmguard.utils.langchain import get_user_text
        >>> get_user_text({"messages": [HumanMessage("hello")]})
        'hello'

        ```
    """
    messages = state["messages"]
    if not messages or not isinstance(messages[-1], HumanMessage):
        return None
    return messages[-1].text
