from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from coola.utils.imports import MissingPackageError, clear_availability_caches

from llmguards.utils.imports import check_nemoguardrails, is_nemoguardrails_available

if TYPE_CHECKING:
    from collections.abc import Generator

MODULE = "llmguards.utils.imports.optional"


@pytest.fixture(autouse=True)
def _clear_caches() -> Generator[None]:
    clear_availability_caches()
    yield
    clear_availability_caches()


#############################################
#     Tests for is_nemoguardrails_available #
#############################################


def test_is_nemoguardrails_available_true() -> None:
    with patch(f"{MODULE}.module_available", return_value=True) as check:
        assert is_nemoguardrails_available()
    check.assert_called_once_with("nemoguardrails")


def test_is_nemoguardrails_available_false() -> None:
    with patch(f"{MODULE}.module_available", return_value=False):
        assert not is_nemoguardrails_available()


def test_is_nemoguardrails_available_is_cached() -> None:
    with patch(f"{MODULE}.module_available", return_value=True) as check:
        is_nemoguardrails_available()
        is_nemoguardrails_available()
    check.assert_called_once()


#########################################
#     Tests for check_nemoguardrails    #
#########################################


def test_check_nemoguardrails_available() -> None:
    with patch(f"{MODULE}.is_nemoguardrails_available", return_value=True):
        check_nemoguardrails()


def test_check_nemoguardrails_missing() -> None:
    with (
        patch(f"{MODULE}.is_nemoguardrails_available", return_value=False),
        pytest.raises(MissingPackageError, match="'nemoguardrails' package is required"),
    ):
        check_nemoguardrails()


def test_check_nemoguardrails_missing_error_name() -> None:
    with (
        patch(f"{MODULE}.is_nemoguardrails_available", return_value=False),
        pytest.raises(MissingPackageError, match="'nemoguardrails' package is required") as info,
    ):
        check_nemoguardrails()
    assert info.value.name == "nemoguardrails"
