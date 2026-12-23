r"""Implement a language guardrail for ``langchain`` agents."""

from __future__ import annotations

__all__ = ["NON_ENGLISH_MESSAGE", "EnglishGuardrailMiddleware"]

from typing import TYPE_CHECKING, Any

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage

from llmguard.utils.langchain import get_user_text

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langgraph.runtime import Runtime

NON_ENGLISH_MESSAGE = "Sorry, I only understand English."

LANGUAGE_PROMPT = (
    "Is the following message written in English? Answer with a single word: "
    "YES or NO.\n\nMessage:\n{text}"
)


class EnglishGuardrailMiddleware(AgentMiddleware):
    r"""Reject the user messages that are not written in English.

    The last message of the conversation is checked once per agent
    invocation, before any model or tool call. If it is a user message
    and the language model does not answer ``YES`` to the question "is
    it written in English?", the agent ends immediately with a refusal:
    the agent model and the tools are never called. Other messages (for
    example when the agent resumes after a tool call) are not checked.

    The guardrail fails closed: any answer other than ``YES`` rejects
    the message. If the model raises, the exception propagates and the
    request is not processed.

    Args:
        model: The chat model used to detect the language.
        blocked_message: The content of the refusal message added to
            the conversation when a message is blocked.

    Example:
        ```pycon
        >>> from langchain.agents import create_agent
        >>> from langchain_ollama import ChatOllama
        >>> from llmguard.langchain import EnglishGuardrailMiddleware
        >>> model = ChatOllama(model="gemma3:4b", temperature=0)  # doctest: +SKIP
        >>> agent = create_agent(
        ...     model=model,
        ...     tools=[],
        ...     middleware=[EnglishGuardrailMiddleware(model)],
        ... )  # doctest: +SKIP

        ```
    """

    def __init__(self, model: BaseChatModel, *, blocked_message: str = NON_ENGLISH_MESSAGE) -> None:
        super().__init__()
        self.model = model
        self.blocked_message = blocked_message

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        del runtime  # unused
        text = get_user_text(state)
        if text is None:
            return None
        answer = self.model.invoke(LANGUAGE_PROMPT.format(text=text)).text
        return None if _is_yes(answer) else self._block()

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        del runtime  # unused
        text = get_user_text(state)
        if text is None:
            return None
        answer = (await self.model.ainvoke(LANGUAGE_PROMPT.format(text=text))).text
        return None if _is_yes(answer) else self._block()

    def _block(self) -> dict[str, Any]:
        r"""Create the state update that ends the agent with a refusal.

        Returns:
            The state update.
        """
        return {"messages": [AIMessage(self.blocked_message)], "jump_to": "end"}


def _is_yes(answer: str) -> bool:
    r"""Indicate if the answer of the language model is ``YES``.

    Args:
        answer: The answer of the language model.

    Returns:
        ``True`` if the answer starts with ``YES`` (case insensitive,
            ignoring the surrounding whitespace).
    """
    return answer.strip().upper().startswith("YES")
