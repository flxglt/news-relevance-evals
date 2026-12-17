"""Shared domain types used across ingest, gates, scoring and evals (see docs/design.md).

Field names are a stable contract: recordings, golden files and reports serialize them.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict


class SourceKind(StrEnum):
    RSS = "rss"
    HN = "hn"


class Article(BaseModel):
    """Metadata only. Article bodies are never fetched or stored."""

    model_config = ConfigDict(frozen=True)

    article_id: str  # sha256(canonical_url)[:16]
    url: str
    canonical_url: str
    title: str
    domain: str  # registrable host, no "www."
    published_at: datetime | None  # tz-aware UTC; HN = submission time (proxy)
    description: str | None  # publisher-provided summary, HTML-stripped, <= 300 chars
    source: SourceKind
    source_ref: str  # feed id ("arstechnica") or HN objectID
    fetched_at: datetime


class Company(BaseModel):
    model_config = ConfigDict(frozen=True)

    company_id: str  # slug, e.g. "nvidia"
    name: str
    ticker: str
    sector: Literal["semiconductors", "cloud", "ev"]
    profile: str  # one line, rendered into the prompt
    aliases: list[str]  # case-insensitive, word-boundary
    cs_aliases: list[str] = []  # case-sensitive (e.g. "Arm", "AWS")
    require_context: list[str] = []  # if non-empty, an ambiguous alias also needs one of these
    negative_contexts: list[str] = []  # regexes that veto a match ("tesla coil")
    # --- gates v2 only (ignored by v1) ---
    domains: list[str] = []  # first-party domains: an article published there implies the entity
    exec_aliases: list[str] = []  # executive names; case-insensitive, imply the entity
    context_v2: list[str] = []  # extra require_context terms (broader business vocabulary)


class DateWindow(BaseModel):
    model_config = ConfigDict(frozen=True)

    start: datetime  # inclusive, UTC
    end: datetime  # exclusive, UTC


class CandidatePair(BaseModel):
    """Unit of labeling and scoring: one article x one watchlist company."""

    model_config = ConfigDict(frozen=True)

    pair_id: str  # f"{article_id}:{company_id}"
    article: Article
    company_id: str


class GateName(StrEnum):
    SOURCE = "source"
    DATE = "date"
    ENTITY = "entity"


class GateDecision(BaseModel):
    pair_id: str
    passed: bool
    failed_gates: list[GateName]  # ALL failing gates (for backtest attribution), in gate order
    reasons: list[str]


class Category(StrEnum):
    """Closed label set shared by rubric, output schema, judge and error analysis."""

    # relevant
    FINANCIAL_RESULTS = "financial_results"
    STRATEGY_MA = "strategy_ma"
    LEADERSHIP_ORG = "leadership_org"
    PRODUCT_BUSINESS = "product_business"
    PARTNERSHIP_CUSTOMER = "partnership_customer"
    LEGAL_REGULATORY = "legal_regulatory"
    OPERATIONS_SUPPLY = "operations_supply"
    # not relevant
    PASSING_MENTION = "passing_mention"
    MARKET_COMMENTARY = "market_commentary"
    CONSUMER_CONTENT = "consumer_content"
    WRONG_ENTITY = "wrong_entity"
    OPINION_NO_NEWS = "opinion_no_news"
    STALE_REHASH = "stale_rehash"
    OTHER_NOT_RELEVANT = "other_not_relevant"


RELEVANT_CATEGORIES: frozenset[Category] = frozenset(
    {
        Category.FINANCIAL_RESULTS,
        Category.STRATEGY_MA,
        Category.LEADERSHIP_ORG,
        Category.PRODUCT_BUSINESS,
        Category.PARTNERSHIP_CUSTOMER,
        Category.LEGAL_REGULATORY,
        Category.OPERATIONS_SUPPLY,
    }
)


class Judgment(BaseModel):
    """Parsed structured output. `relevant` is derived, never asked of the model."""

    rationale: str
    category: Category

    @property
    def relevant(self) -> bool:
        return self.category in RELEVANT_CATEGORIES


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    batch: bool = False


class ScoreStatus(StrEnum):
    OK = "ok"
    REFUSED = "refused"
    INVALID_OUTPUT = "invalid_output"
    ERROR = "error"
    BUDGET_EXCEEDED = "budget_exceeded"


class ScoreOutcome(BaseModel):
    pair_id: str
    model: str
    status: ScoreStatus
    judgment: Judgment | None
    usage: Usage | None
    request_key: str
    error: str | None = None


class Scorer(Protocol):
    """Implemented by newsrel.scoring.LLMScorer; pipeline/tests inject fakes."""

    def score(self, pairs: Sequence[CandidatePair]) -> list[ScoreOutcome]: ...


class LabelSource(StrEnum):
    JUDGE = "judge"  # two-pass Claude agent consensus, no author or adjudication label
    AUTHOR_CONFIRMED = "author_confirmed"  # author (post-correction) label == judge label
    AUTHOR_OVERRIDDEN = "author_overridden"  # author (post-correction) label != judge; author wins


class GoldenItem(BaseModel):
    pair_id: str
    article: Article
    company_id: str
    label: bool  # final label used for metrics
    category: Category  # final category
    label_source: LabelSource
    judge_category: Category
    judge_rationale: str
    author_label: bool | None = None  # post-correction label; blind originals in labeling/
    author_note: str | None = None


class RunStatus(StrEnum):
    SUCCEEDED = "succeeded"
    DEGRADED = "degraded"  # some pairs failed scoring, under threshold; published without them
    FAILED = "failed"  # fail-closed: nothing published


class RunManifest(BaseModel):
    run_id: str
    run_date: date
    config_hash: str
    started_at: datetime
    finished_at: datetime | None = None
    status: RunStatus | None = None
    counts: dict[str, int] = {}  # fetched, deduped, pairs, gated_out, scored, relevant, failed
    cost_usd: float = 0.0
    failures: list[str] = []
