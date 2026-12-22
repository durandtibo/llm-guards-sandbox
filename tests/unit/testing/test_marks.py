from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from llmguards.testing import marks

if TYPE_CHECKING:
    from collections.abc import Generator


@pytest.fixture
def nemoguardrails_row(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    r"""Patch the check and drop the cached marks."""
    monkeypatch.setitem(marks._DEPENDENCIES, "nemoguardrails", (lambda: True, "X"))
    for suffix in ("_available", "_not_available"):
        monkeypatch.delitem(vars(marks), f"nemoguardrails{suffix}", raising=False)
    yield
    for suffix in ("_available", "_not_available"):
        vars(marks).pop(f"nemoguardrails{suffix}", None)


@pytest.mark.usefixtures("nemoguardrails_row")
def test_nemoguardrails_available_mark() -> None:
    assert marks.nemoguardrails_available.args[0] is False


@pytest.mark.usefixtures("nemoguardrails_row")
def test_nemoguardrails_not_available_mark() -> None:
    assert marks.nemoguardrails_not_available.args[0] is True


@pytest.mark.usefixtures("nemoguardrails_row")
def test_nemoguardrails_available_reason() -> None:
    assert marks.nemoguardrails_available.kwargs["reason"] == "Requires X"


@pytest.mark.usefixtures("nemoguardrails_row")
def test_mark_is_cached() -> None:
    assert marks.nemoguardrails_available is marks.nemoguardrails_available


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="has no attribute 'unknown_available'"):
        _ = marks.unknown_available


def test_dir_is_sorted_all() -> None:
    assert dir(marks) == sorted(marks.__all__)
