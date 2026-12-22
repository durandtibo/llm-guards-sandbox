from __future__ import annotations

import pytest
from coola.utils.imports import MissingPackageError

from llmguards.testing.marks import nemoguardrails_available, nemoguardrails_not_available
from llmguards.utils.imports import check_nemoguardrails

#########################################
#     Tests for check_nemoguardrails    #
#########################################


@nemoguardrails_available
def test_check_nemoguardrails_installed() -> None:
    check_nemoguardrails()


@nemoguardrails_not_available
def test_check_nemoguardrails_not_installed() -> None:
    with pytest.raises(MissingPackageError, match="'nemoguardrails' package is required"):
        check_nemoguardrails()
