r"""Contain the availability checks of the optional libraries.

``is_<package>_available`` indicates if a library can be imported and
``check_<package>`` raises a ``MissingPackageError`` if it cannot.
"""

from __future__ import annotations

__all__ = ["check_nemoguardrails", "is_nemoguardrails_available"]

from llmguards.utils.imports.package import (
    availability_cache,
    module_available,
    raise_package_missing_error,
)


@availability_cache
def is_nemoguardrails_available() -> bool:
    r"""Indicate if the ``nemoguardrails`` package is installed and can
    be imported.

    Returns:
        ``True`` if ``nemoguardrails`` is available otherwise ``False``.

    Example:
        ```pycon
        >>> from llmguards.utils.imports import is_nemoguardrails_available
        >>> is_nemoguardrails_available()

        ```
    """
    return module_available("nemoguardrails")


def check_nemoguardrails() -> None:
    r"""Check if the ``nemoguardrails`` package is installed.

    Raises:
        MissingPackageError: if the ``nemoguardrails`` package is not
            installed.

    Example:
        ```pycon
        >>> from llmguards.utils.imports import check_nemoguardrails
        >>> check_nemoguardrails()

        ```
    """
    if not is_nemoguardrails_available():
        raise_package_missing_error("nemoguardrails")
