from __future__ import annotations

import pytest
from pydantic import ValidationError

from newsrel.llm.schema import TOOL_NAME, TOOL_SCHEMA, JudgmentOut, to_judgment
from newsrel.models import RELEVANT_CATEGORIES, Category


def test_schema_enum_matches_category() -> None:
    assert TOOL_SCHEMA["properties"]["category"]["enum"] == [c.value for c in Category]


def test_schema_shape() -> None:
    assert TOOL_NAME == "record_judgment"
    assert TOOL_SCHEMA["required"] == ["rationale", "category"]
    assert TOOL_SCHEMA["additionalProperties"] is False
    for prop in TOOL_SCHEMA["properties"].values():
        assert "minLength" not in prop and "maxLength" not in prop


def test_rationale_comes_first() -> None:
    assert list(JudgmentOut.model_fields) == ["rationale", "category"]
    assert list(TOOL_SCHEMA["properties"]) == ["rationale", "category"]


def test_to_judgment_valid_derives_relevant() -> None:
    j = to_judgment({"rationale": "Earnings.", "category": "financial_results"})
    assert j.category is Category.FINANCIAL_RESULTS and j.relevant
    n = to_judgment({"rationale": "Aside.", "category": "passing_mention"})
    assert not n.relevant


@pytest.mark.parametrize(
    "bad",
    [
        {"rationale": "x", "category": "nope"},
        {"category": "wrong_entity"},
        {"rationale": "x"},
        {"rationale": "x", "category": "wrong_entity", "relevant": True},
    ],
)
def test_to_judgment_rejects(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        to_judgment(bad)


def test_all_categories_roundtrip() -> None:
    for c in Category:
        j = to_judgment({"rationale": "r", "category": c.value})
        assert j.relevant == (c in RELEVANT_CATEGORIES)
