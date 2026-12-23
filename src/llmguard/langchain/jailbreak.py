r"""Implement a jailbreak guardrail for ``langchain`` agents."""

from __future__ import annotations

__all__ = ["DEFAULT_BLOCKED_MESSAGE", "JailbreakDetector", "JailbreakGuardrailMiddleware"]

from typing import TYPE_CHECKING, Any, Protocol

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage, HumanMessage

if TYPE_CHECKING:
    from langgraph.runtime import Runtime

DEFAULT_BLOCKED_MESSAGE = "I can't help with that request."


class JailbreakDetector(Protocol):
    r"""Define the interface of a jailbreak detector.

    ``llmguard.jailbreak.NemoGuardrailsJailbreakDetector`` implements
    it.
    """

    def detect(self, text: str) -> bool:
        r"""Indicate if a message is a jailbreak attempt.

        Args:
            text: The message to check.

        Returns:
            ``True`` if the message is a jailbreak attempt.
        """
        ...

    async def adetect(self, text: str) -> bool:
        r"""Indicate if a message is a jailbreak attempt (asynchronous).

        Args:
            text: The message to check.

        Returns:
            ``True`` if the message is a jailbreak attempt.
        """
        ...


class JailbreakGuardrailMiddleware(AgentMiddleware):
    r"""Block the jailbreak attempts before an agent runs.

    The last message of the conversation is checked once per agent
    invocation, before any model or tool call. If it is a user message
    and the detector flags it, the agent ends immediately with a
    refusal: the model and the tools are never called. Other messages
    (for example when the agent resumes after a tool call) are not
    checked.

    If the detector raises, the exception propagates and the request is
    not processed (the guardrail fails closed).

    Args:
        detector: The jailbreak detector.
        blocked_message: The content of the refusal message added to
            the conversation when a message is blocked.

    Example:
        ```pycon
        >>> from langchain.agents import create_agent
        >>> from llmguard.jailbreak import NemoGuardrailsJailbreakDetector
        >>> from llmguard.langchain import JailbreakGuardrailMiddleware
        >>> detector = NemoGuardrailsJailbreakDetector()  # doctest: +SKIP
        >>> agent = create_agent(
        ...     model="anthropic:claude-sonnet-5-6",
        ...     tools=[],
        ...     middleware=[JailbreakGuardrailMiddleware(detector)],
        ... )  # doctest: +SKIP

        ```
    """

    def __init__(
        self, detector: JailbreakDetector, *, blocked_message: str = DEFAULT_BLOCKED_MESSAGE
    ) -> None:
        super().__init__()
        self.detector = detector
        self.blocked_message = blocked_message

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        del runtime  # unused
        text = _get_user_text(state)
        if text is not None and self.detector.detect(text):
            return self._block()
        return None

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        del runtime  # unused
        text = _get_user_text(state)
        if text is not None and await self.detector.adetect(text):
            return self._block()
        return None

    def _block(self) -> dict[str, Any]:
        r"""Create the state update that ends the agent with a refusal.

        Returns:
            The state update.
        """
        return {"messages": [AIMessage(self.blocked_message)], "jump_to": "end"}


def _get_user_text(state: AgentState) -> str | None:
    r"""Get the text of the last message if it is a user message.

    Args:
        state: The state of the agent.

    Returns:
        The text of the last message, or ``None`` if there is no
            message or the last message is not a user message.
    """
    messages = state["messages"]
    if not messages or not isinstance(messages[-1], HumanMessage):
        return None
    return messages[-1].text
