r"""Helpers to detect and validate optional dependencies."""

from __future__ import annotations

__all__ = [
    "MissingPackageError",
    "availability_cache",
    "check_nemoguardrails",
    "check_package",
    "clear_availability_caches",
    "is_nemoguardrails_available",
    "module_available",
    "package_available",
    "raise_package_missing_error",
]

from llmguards.utils.imports.optional import check_nemoguardrails, is_nemoguardrails_available
from llmguards.utils.imports.package import (
    MissingPackageError,
    availability_cache,
    check_package,
    clear_availability_caches,
    module_available,
    package_available,
    raise_package_missing_error,
)
