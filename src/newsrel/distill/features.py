"""Shared student input text (pure; imported by the TF-IDF, BERT and Qwen backends).

All students read the same fields: company name, ticker, sector and one-line profile, plus
headline, source domain and description. The publication date is never part of the text or the
flags: training dates (May to November) and golden dates (December) never overlap, so a date
feature could only learn a spurious shift. The date gate handles recency.

Masking (used by TF-IDF; encoders read the unmasked text): the pair's own company aliases,
case-sensitive aliases, executive aliases and display name become ``__CO__``; every other watchlist
company's become ``__OTHER__``. The pair's own company wins when a term is shared.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from newsrel.entities import loose_mention, strict_match
from newsrel.models import Article, Company, SourceKind

CO_TOKEN = "__CO__"
OTHER_TOKEN = "__OTHER__"

FLAG_NAMES: tuple[str, ...] = (
    "loose_mention",
    "entity_match_v2",
    "alias_in_headline",
    "headline_starts_with_alias",
    "has_description",
    "is_hn",
)


@dataclass(frozen=True)
class StudentInput:
    """Text for one (article, company) pair. ``pair_text`` is the single-string form."""

    company_text: str
    item_text: str

    @property
    def pair_text(self) -> str:
        return f"{self.company_text} || {self.item_text}"


def company_text(company: Company) -> str:
    return f"{company.name} ({company.ticker}), {company.sector}. {company.profile}"


def item_text(article: Article, *, title: str | None = None, description: str | None = None) -> str:
    """Headline, source domain, description. No date. ``title``/``description`` override the
    article fields (used to pass masked text)."""
    t = article.title if title is None else title
    d = article.description if description is None else description
    parts = [f"headline: {t.strip()}", f"source: {article.domain}"]
    if d and d.strip():
        parts.append(f"description: {d.strip()}")
    return " | ".join(parts)


def _terms(company: Company) -> list[tuple[str, bool]]:
    """(term, case_insensitive) for every name the company is known by."""
    out: list[tuple[str, bool]] = [(company.name, True)]
    out += [(a, True) for a in (*company.aliases, *company.exec_aliases)]
    out += [(a, False) for a in company.cs_aliases]
    return [(t.strip(), ci) for t, ci in out if t.strip()]


def mask_text(text: str, company: Company, watchlist: Sequence[Company]) -> str:
    """Replace the company's names with ``__CO__`` and other watchlist companies' with
    ``__OTHER__`` (word-boundary; case-insensitive except ``cs_aliases``). Single pass, longest
    term first, so an alias never matches inside a replacement or a longer alias."""
    ci: dict[str, str] = {}
    cs: dict[str, str] = {}
    ordered = [c for c in watchlist if c.company_id != company.company_id] + [company]
    for c in ordered:  # own company last, so it overrides shared terms
        token = CO_TOKEN if c.company_id == company.company_id else OTHER_TOKEN
        for term, insensitive in _terms(c):
            (ci if insensitive else cs)[term.lower() if insensitive else term] = token
    alts = sorted(
        [(t, True) for t in ci] + [(t, False) for t in cs], key=lambda x: (-len(x[0]), x[0])
    )
    if not alts:
        return text
    body = "|".join(f"(?i:{re.escape(t)})" if i else re.escape(t) for t, i in alts)
    rx = re.compile(rf"(?<!\w)(?:{body})(?!\w)")

    def sub(m: re.Match[str]) -> str:
        s = m.group(0)
        return cs.get(s) or ci.get(s.lower()) or CO_TOKEN

    return rx.sub(sub, text)


def _alias_regex(company: Company) -> re.Pattern[str]:
    alts = [f"(?i:{re.escape(t)})" if i else re.escape(t) for t, i in _terms(company)]
    return re.compile(rf"(?<!\w)(?:{'|'.join(alts)})(?!\w)")


def flag_features(article: Article, company: Company) -> dict[str, float]:
    """Boolean features as 0.0/1.0, keyed by ``FLAG_NAMES`` (all unmasked, no date)."""
    rx = _alias_regex(company)
    title = article.title.strip()
    m = rx.search(title)
    return {
        "loose_mention": float(loose_mention(article, company)),
        "entity_match_v2": float(strict_match(article, company, "v2").matched),
        "alias_in_headline": float(m is not None),
        "headline_starts_with_alias": float(m is not None and m.start() == 0),
        "has_description": float(bool(article.description and article.description.strip())),
        "is_hn": float(article.source == SourceKind.HN),
    }


def build_input(
    article: Article,
    company: Company,
    watchlist: Sequence[Company] | None = None,
    *,
    masked: bool = False,
) -> StudentInput:
    """The one entry point for student text. ``masked=True`` needs ``watchlist``.

    Unmasked item_text: ``headline: Nvidia unveils Rubin | source: example.com | description: ...``
    Masked item_text:   ``headline: __CO__ unveils Rubin | source: example.com | description: ...``
    """
    if not masked:
        return StudentInput(company_text(company), item_text(article))
    if watchlist is None:
        raise ValueError("masked=True requires the watchlist")
    desc = mask_text(article.description, company, watchlist) if article.description else None
    return StudentInput(
        company_text(company),
        item_text(article, title=mask_text(article.title, company, watchlist), description=desc),
    )
