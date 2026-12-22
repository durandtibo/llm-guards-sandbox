r"""Define some pytest marks for testing.

`pytest` is required to use these marks.

Each optional dependency has a pair of marks: ``<name>_available`` skips
the test unless the dependency is available, and
``<name>_not_available`` skips it if the dependency is available. They
are created by ``requires`` from one row of ``_DEPENDENCIES``, so
supporting a new dependency takes one line.
"""

from __future__ import annotations

__all__ = ["requires"]

from typing import TYPE_CHECKING, NamedTuple

import pytest

from llmguards.utils.imports import is_nemoguardrails_available

if TYPE_CHECKING:
    from collections.abc import Callable


def requires(is_available: bool, name: str) -> tuple[pytest.MarkDecorator, pytest.MarkDecorator]:
    r"""Create the pair of marks for a dependency.

    Args:
        is_available: Whether the dependency is available.
        name: The name of the dependency in the skip reasons.

    Returns:
        The ``(available, not_available)`` marks. The first one skips
            the test if the dependency is not available, the second one
            skips it if the dependency is available.

    Example:
        ```pycon
        >>> from llmguards.testing.marks import requires
        >>> available, not_available = requires(True, "NeMo Guardrails")
        >>> available.kwargs["reason"]
        'Requires NeMo Guardrails'
        >>> not_available.kwargs["reason"]
        'Skip if NeMo Guardrails is available'

        ```
    """
    return (
        pytest.mark.skipif(not is_available, reason=f"Requires {name}"),
        pytest.mark.skipif(is_available, reason=f"Skip if {name} is available"),
    )


class _Dependency(NamedTuple):
    r"""Describe an optional dependency used by a mark.

    Attributes:
        is_available: The check of the library, called on first use.
        name: The name of the dependency, used in the reasons.
    """

    is_available: Callable[[], bool]
    name: str


# The availability is checked when the marks are first accessed, not when this module is
# imported, because the checks import the packages, which can be slow.
# One row per dependency: the only place to edit to support a new one.
_DEPENDENCIES: dict[str, _Dependency] = {
    "nemoguardrails": _Dependency(is_nemoguardrails_available, "NeMo Guardrails"),
}

__all__ += [
    f"{key}{suffix}" for key in _DEPENDENCIES for suffix in ("_available", "_not_available")
]


def __getattr__(name: str) -> pytest.MarkDecorator:
    for suffix in ("_available", "_not_available"):
        key = name.removesuffix(suffix)
        if name.endswith(suffix) and key in _DEPENDENCIES:
            dependency = _DEPENDENCIES[key]
            available, not_available = requires(dependency.is_available(), dependency.name)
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
