"""Deterministic gates run before any LLM call: source, date, entity."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import timedelta

from newsrel.config import GateConfig, GatesVersion, SourceGateConfig, SourcesConfig
from newsrel.entities import strict_match
from newsrel.models import (
    Article,
    CandidatePair,
    Company,
    DateWindow,
    GateDecision,
    GateName,
    SourceKind,
)

_YEAR_TAG = re.compile(r"\((19|20)\d{2}\)")


def _on_domain(domain: str, d: str) -> bool:
    return domain == d or domain.endswith("." + d)


def source_gate(
    article: Article, cfg: SourceGateConfig, version: GatesVersion = "v1"
) -> tuple[bool, str | None]:
    domain = article.domain.lower()
    hn_ok: set[str] = set()
    if version == "v2" and article.source == SourceKind.HN:
        hn_ok = {d.lower().removeprefix("www.") for d in cfg.hn_title_domains}
    for deny in cfg.deny_domains:
        d = deny.lower().removeprefix("www.")
        if _on_domain(domain, d) and not any(_on_domain(d, h) for h in hn_ok):
            return False, f"denied_domain:{d}"
    for pattern in cfg.deny_url_patterns:
        if re.search(pattern, article.url, re.IGNORECASE):
            return False, f"denied_url_pattern:{pattern}"
    return True, None


def date_gate(article: Article, window: DateWindow, cfg: GateConfig) -> tuple[bool, str | None]:
    """Fail-closed: a missing date fails. Window is [start, end + slack)."""
    published = article.published_at
    if published is None:
        return False, "missing_date"
    start = window.start
    if cfg.version == "v2":
        start -= timedelta(days=cfg.lookback_grace_days)
    if published < start:
        return False, "before_window"
    if published >= window.end + timedelta(hours=cfg.future_slack_hours):
        return False, "after_window"
    if cfg.stale_year_tag:
        for m in _YEAR_TAG.finditer(article.title):
            year = int(m.group(0)[1:-1])
            if year < window.start.year:
                return False, f"stale_year_tag:{year}"
    return True, None


def entity_gate(
    pair: CandidatePair, company: Company, version: GatesVersion = "v1"
) -> tuple[bool, str | None]:
    m = strict_match(pair.article, company, version)
    if m.matched:
        return True, None
    if m.vetoed_by is not None:
        return False, f"vetoed:{m.vetoed_by}"
    if m.needed_context:
        return False, f"missing_context:{m.alias}"
    return False, "no_entity_match"


def apply_gates(
    pairs: Sequence[CandidatePair],
    watchlist: Sequence[Company],
    window: DateWindow,
    sources: SourcesConfig,
    cfg: GateConfig,
) -> list[GateDecision]:
    """Evaluate ALL gates for every pair (for attribution); pass only if none fail."""
    by_id = {c.company_id: c for c in watchlist}
    decisions: list[GateDecision] = []
    for pair in pairs:
        failed: list[GateName] = []
        reasons: list[str] = []
        ok, why = source_gate(pair.article, sources.source_gate, cfg.version)
        if not ok:
            failed.append(GateName.SOURCE)
            reasons.append(why or "source")
        ok, why = date_gate(pair.article, window, cfg)
        if not ok:
            failed.append(GateName.DATE)
            reasons.append(why or "date")
        company = by_id.get(pair.company_id)
        if company is None:
            failed.append(GateName.ENTITY)
            reasons.append("unknown_company")
        else:
            ok, why = entity_gate(pair, company, cfg.version)
            if not ok:
                failed.append(GateName.ENTITY)
                reasons.append(why or "entity")
        decisions.append(
            GateDecision(
                pair_id=pair.pair_id, passed=not failed, failed_gates=failed, reasons=reasons
            )
        )
    return decisions
