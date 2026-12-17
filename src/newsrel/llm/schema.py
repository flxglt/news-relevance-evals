"""Structured-output schema: the `record_judgment` tool input."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from pydantic import BaseModel, ConfigDict

from newsrel.models import Category, Judgment


class JudgmentOut(BaseModel):
    """Field order matters: rationale first, so the model reasons before it answers."""

    model_config = ConfigDict(extra="forbid")

    rationale: str
    category: Category


TOOL_NAME: Final = "record_judgment"

# Hand-written: Bedrock tool schemas do not support minLength/maxLength.
TOOL_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "rationale": {
            "type": "string",
            "description": "One sentence (at most 25 words) naming the deciding fact.",
        },
        "category": {
            "type": "string",
            "enum": [c.value for c in Category],
            "description": "Exactly one category from the rubric.",
        },
    },
    "required": ["rationale", "category"],
    "additionalProperties": False,
}


def to_judgment(tool_input: Mapping[str, Any]) -> Judgment:
    """Validate a tool input into a Judgment. Raises pydantic.ValidationError."""
    out = JudgmentOut.model_validate(dict(tool_input))
    return Judgment(rationale=out.rationale, category=out.category)
