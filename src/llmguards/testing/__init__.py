r"""Provide ``pytest`` marks to test code that has optional
dependencies (e.g. ``nemoguardrails``).

Import a mark from ``llmguards.testing.marks`` and use it as a test
decorator, e.g. ``@nemoguardrails_available`` skips the test unless
``nemoguardrails`` is installed.

``pytest`` is required to use this package.
"""

from __future__ import annotations

__all__: list[str] = []
