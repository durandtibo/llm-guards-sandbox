from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from llmguards.testing import marks

if TYPE_CHECKING:
    from collections.abc import Generator


@pytest.fixture
def nemoguardrails_row(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    r"""Patch the check and drop the cached marks."""
    monkeypatch.setitem(marks._DEPENDENCIES, "nemoguardrails", marks._Dependency(lambda: True, "X"))
    for suffix in ("_available", "_not_available"):
        monkeypatch.delitem(vars(marks), f"nemoguardrails{suffix}", raising=False)
    yield
    for suffix in ("_available", "_not_available"):
        vars(marks).pop(f"nemoguardrails{suffix}", None)


#############################
#     Tests for requires    #
#############################


def test_requires_available_does_not_skip_when_available() -> None:
    available, _ = marks.requires(True, "NeMo")
    assert available.args[0] is False


def test_requires_available_skips_when_not_available() -> None:
    available, _ = marks.requires(False, "NeMo")
    assert available.args[0] is True


def test_requires_not_available_skips_when_available() -> None:
    _, not_available = marks.requires(True, "NeMo")
    assert not_available.args[0] is True


def test_requires_reason_available() -> None:
    available, _ = marks.requires(True, "NeMo")
    assert available.kwargs["reason"] == "Requires NeMo"


def test_requires_reason_not_available() -> None:
    _, not_available = marks.requires(True, "NeMo")
    assert not_available.kwargs["reason"] == "Skip if NeMo is available"


#################################
#     Tests for the attributes  #
#################################


@pytest.mark.usefixtures("nemoguardrails_row")
def test_nemoguardrails_available_mark() -> None:
    assert marks.nemoguardrails_available.args[0] is False


@pytest.mark.usefixtures("nemoguardrails_row")
def test_nemoguardrails_not_available_mark() -> None:
    assert marks.nemoguardrails_not_available.args[0] is True


@pytest.mark.usefixtures("nemoguardrails_row")
def test_mark_is_cached() -> None:
    assert marks.nemoguardrails_available is marks.nemoguardrails_available


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="has no attribute 'unknown_available'"):
        _ = marks.unknown_available


def test_all() -> None:
    assert marks.__all__ == [
        "requires",
        "nemoguardrails_available",
        "nemoguardrails_not_available",
    ]


def test_dir_is_sorted_all() -> None:
    assert dir(marks) == sorted(marks.__all__)
