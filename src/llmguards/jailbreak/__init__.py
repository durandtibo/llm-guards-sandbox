r"""Contain the jailbreak detectors."""

from __future__ import annotations

__all__ = ["DEFAULT_PROMPT", "NemoGuardrailsJailbreakDetector"]

from llmguards.jailbreak.nemoguardrails import DEFAULT_PROMPT, NemoGuardrailsJailbreakDetector
