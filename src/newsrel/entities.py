"""Entity matching: a recall-oriented loose pass (candidate generation) and a strict pass (gate)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel

from newsrel.config import GatesVersion
from newsrel.models import Article, CandidatePair, Company


class EntityMatch(BaseModel):
    matched: bool
    alias: str | None = None
    field: Literal["title", "description", "domain"] | None = None
    vetoed_by: str | None = None
    needed_context: bool = False


def _fields(article: Article) -> list[tuple[Literal["title", "description"], str]]:
    out: list[tuple[Literal["title", "description"], str]] = [("title", article.title)]
    if article.description:
        out.append(("description", article.description))
    return out


def loose_mention(article: Article, company: Company) -> bool:
    """Case-insensitive substring of any alias or case-sensitive alias, in title or description."""
    text = " ".join(t for _, t in _fields(article)).lower()
    return any(a.lower() in text for a in (*company.aliases, *company.cs_aliases))


@lru_cache(maxsize=4096)
def _word_re(alias: str, case_sensitive: bool) -> re.Pattern[str]:
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", flags)


@lru_cache(maxsize=4096)
def _neg_re(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


@lru_cache(maxsize=4096)
def _ctx_re(term: str) -> re.Pattern[str]:
    # Short terms ("ai", "ev", "oci") need both boundaries; longer ones match as prefixes
    # ("licens" -> licensing, "royalt" -> royalties).
    tail = r"(?!\w)" if len(term) <= 3 else ""
    return re.compile(rf"(?<!\w){re.escape(term)}{tail}", re.IGNORECASE)


@lru_cache(maxsize=4096)
def _compound_re(alias: str) -> re.Pattern[str]:
    # Product-style compounds: the alias followed by a digit or a capital ("Oracle24Shell",
    # "AMDGPU"). Case-sensitive on purpose; such tokens are distinctive enough to skip context.
    return re.compile(rf"(?<!\w){re.escape(alias)}(?=[A-Z0-9])")


def _is_first_party(domain: str, company: Company) -> bool:
    d = domain.lower().removeprefix("www.")
    return any(d == f or d.endswith("." + f) for f in (x.lower() for x in company.domains))


def _strict_match_v2(article: Article, company: Company) -> EntityMatch:
    """v2: v1 plus first-party domains, executive aliases, compound product tokens, per-field
    vetoes (a pattern can no longer match across the title/description seam) and `context_v2`."""
    if _is_first_party(article.domain, company):
        return EntityMatch(matched=True, alias=article.domain, field="domain")
    fields = _fields(article)
    hit: tuple[str, Literal["title", "description"], bool] | None = None  # alias, field, is_cs
    waive_context = False
    for fld, text in fields:
        for alias in (*company.aliases, *company.exec_aliases):
            if _word_re(alias, False).search(text):
                hit = (alias, fld, False)
                break
        if hit is None:
            for alias in company.cs_aliases:
                if _word_re(alias, True).search(text):
                    hit = (alias, fld, True)
                    break
                if _compound_re(alias).search(text):
                    hit = (alias, fld, True)
                    waive_context = True
                    break
        if hit is not None:
            break
    if hit is None:
        return EntityMatch(matched=False)
    alias, fld, is_cs = hit
    for neg in company.negative_contexts:
        if any(_neg_re(neg).search(text) for _, text in fields):
            return EntityMatch(matched=False, alias=alias, field=fld, vetoed_by=neg)
    full_text = " ".join(t for _, t in fields)
    terms = (*company.require_context, *company.context_v2)
    needs_ctx = is_cs and bool(company.require_context) and not waive_context
    if needs_ctx and not any(_ctx_re(c).search(full_text) for c in terms):
        return EntityMatch(matched=False, alias=alias, field=fld, needed_context=True)
    return EntityMatch(matched=True, alias=alias, field=fld, needed_context=needs_ctx)


def strict_match(article: Article, company: Company, version: GatesVersion = "v1") -> EntityMatch:
    """Word-boundary alias match with case-sensitive aliases, context terms and veto regexes.

    v1: veto regexes run over title + description joined and override any alias match.
    """
    if version == "v2":
        return _strict_match_v2(article, company)
    fields = _fields(article)
    full_text = " ".join(t for _, t in fields)

    hit: tuple[str, Literal["title", "description"], bool] | None = None  # alias, field, is_cs
    for fld, text in fields:
        for alias in company.aliases:
            if _word_re(alias, False).search(text):
                hit = (alias, fld, False)
                break
        if hit is None:
            for alias in company.cs_aliases:
                if _word_re(alias, True).search(text):
                    hit = (alias, fld, True)
                    break
        if hit is not None:
            break
    if hit is None:
        return EntityMatch(matched=False)

    alias, fld, is_cs = hit
    for neg in company.negative_contexts:
        if _neg_re(neg).search(full_text):
            return EntityMatch(matched=False, alias=alias, field=fld, vetoed_by=neg)

    needs_ctx = is_cs and bool(company.require_context)
    if needs_ctx and not any(_ctx_re(c).search(full_text) for c in company.require_context):
        return EntityMatch(matched=False, alias=alias, field=fld, needed_context=True)
    return EntityMatch(matched=True, alias=alias, field=fld, needed_context=needs_ctx)


def build_pairs(
    articles: Sequence[Article],
    watchlist: Sequence[Company],
    hn_query_company: Mapping[str, Sequence[str]],
) -> list[CandidatePair]:
    """Pair an article with a company if it loosely mentions it OR came from that company's
    HN query. Order: article order, then watchlist order."""
    pairs: list[CandidatePair] = []
    for art in articles:
        queried = set(hn_query_company.get(art.article_id, ()))
        for company in watchlist:
            if company.company_id in queried or loose_mention(art, company):
                pairs.append(
                    CandidatePair(
                        pair_id=f"{art.article_id}:{company.company_id}",
                        article=art,
                        company_id=company.company_id,
                    )
                )
    return pairs
