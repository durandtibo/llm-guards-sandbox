r"""Contain the integrations with ``langchain``."""

from __future__ import annotations

__all__ = ["JailbreakDetector", "JailbreakGuardrailMiddleware"]

from llmguard.langchain.jailbreak import JailbreakDetector, JailbreakGuardrailMiddleware
