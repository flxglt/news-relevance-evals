"""Prompt rendering. Output must be byte-stable: it is the cached prefix and part of every key."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from newsrel.config import REPO_ROOT
from newsrel.models import CandidatePair, Company

RUBRIC_PATH: Final = REPO_ROOT / "prompts" / "rubric.md"
TEMPLATE_PATH: Final = REPO_ROOT / "prompts" / "scorer_system.md"


def load_rubric(path: Path = RUBRIC_PATH) -> str:
    return path.read_text(encoding="utf-8")


def load_template(path: Path = TEMPLATE_PATH) -> str:
    return path.read_text(encoding="utf-8")


def prompt_version(rubric_md: str, template: str) -> str:
    return hashlib.sha256((rubric_md + "\x00" + template).encode("utf-8")).hexdigest()[:8]


def _safe_version() -> str:
    try:
        return prompt_version(load_rubric(), load_template())
    except OSError:  # installed without the repo's prompts/ directory
        return "unknown"


PROMPT_VERSION: Final[str] = _safe_version()


def render_watchlist(watchlist: Sequence[Company]) -> str:
    lines = [
        f"- `{c.company_id}` | {c.name} ({c.ticker}, {c.sector}) | {c.profile}"
        for c in sorted(watchlist, key=lambda c: c.company_id)
    ]
    return "\n".join(lines)


def render_system(watchlist: Sequence[Company], rubric_md: str, template: str) -> str:
    """Byte-stable for the same inputs (companies sorted by id). Uses replace, not format,
    because the rubric may contain braces."""
    return template.replace("{rubric}", rubric_md.strip()).replace(
        "{watchlist}", render_watchlist(watchlist)
    )


def render_user(pair: CandidatePair, company: Company) -> str:
    art = pair.article
    published = f"{art.published_at:%Y-%m-%d}" if art.published_at is not None else "unknown"
    return (
        f"Company: {company.company_id} ({company.name})\n"
        f"Headline: {art.title}\n"
        f"Source: {art.domain}\n"
        f"Published: {published}\n"
        f"Description: {art.description or '(none)'}"
    )
