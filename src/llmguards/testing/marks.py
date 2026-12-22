r"""Define some pytest marks for testing.

`pytest` is required to use these marks.

Each optional dependency has a pair of marks: ``<name>_available`` skips
the test unless the dependency is available, and
``<name>_not_available`` skips it if the dependency is available. They
are created by ``coola.testing.marks.requires`` from one row of
``_DEPENDENCIES``, so supporting a new dependency takes one line.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.testing.marks import requires

from llmguards.utils.imports import is_nemoguardrails_available

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest

# The availability is checked when the marks are first accessed, not when this module is
# imported, because the checks import the packages, which can be slow.
# One row per dependency, ``(check, name in the skip reasons)``: the only place to edit.
_DEPENDENCIES: dict[str, tuple[Callable[[], bool], str]] = {
    "nemoguardrails": (is_nemoguardrails_available, "NeMo Guardrails"),
}

__all__ = [f"{key}{suffix}" for key in _DEPENDENCIES for suffix in ("_available", "_not_available")]


def __getattr__(name: str) -> pytest.MarkDecorator:
    for suffix in ("_available", "_not_available"):
        key = name.removesuffix(suffix)
        if name.endswith(suffix) and key in _DEPENDENCIES:
            is_available, label = _DEPENDENCIES[key]
            available, not_available = requires(is_available(), label)
            # Cached: ``__getattr__`` is not called again for these names.
            globals()[f"{key}_available"] = available
            globals()[f"{key}_not_available"] = not_available
            return globals()[name]
    msg = (
        f"module {__name__!r} has no attribute {name!r}, the valid names are: {', '.join(__all__)}"
    )
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(__all__)
