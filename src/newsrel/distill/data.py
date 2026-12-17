"""Distillation training data: tiers, seeded sampling, leakage filter, temporal split, weights.

Pure and offline. Every selection is keyed on ``sha256(seed | salt | pair_id)``, never on input
order or a shared RNG stream, so the sample is independent of fetch order.

The leakage filter in this module is the only distill code that reads the golden set.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from newsrel.dedup import dedup_articles, normalize_title
from newsrel.ingest.normalize import canonicalize_url
from newsrel.models import Article, CandidatePair, Company, SourceKind

DEFAULT_SEED = 23
DEFAULT_N = 4080
WINDOW_START = datetime(2026, 5, 28, tzinfo=UTC)
WINDOW_END = datetime(2026, 11, 26, tzinfo=UTC)  # exclusive
VAL_START = datetime(2026, 10, 29, tzinfo=UTC)  # last 4 weekly windows form `val`
TIER_SHARES: Mapping[str, float] = {"strict": 0.60, "loose": 0.15}  # none = remainder
STRICT_COMPANY_CAP = 300
RSS_TIER_SHARE = 0.40
TOKEN_JACCARD = 0.7
NGRAM_JACCARD = 0.8
MIN_TOKENS = 4
NGRAM = 5
NEAR_MISS_LOW = 0.5

_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "by",
        "with",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "he",
        "she",
        "they",
        "we",
        "you",
        "i",
        "his",
        "her",
        "their",
        "our",
        "your",
        "not",
        "no",
        "than",
        "then",
        "so",
        "if",
        "into",
        "about",
        "over",
        "after",
        "before",
        "up",
        "down",
        "out",
        "off",
        "how",
        "what",
        "why",
        "who",
        "when",
        "where",
        "which",
        "will",
        "can",
        "could",
        "would",
        "should",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "more",
        "most",
        "new",
        "says",
        "say",
        "said",
    ]
)


class Tier(StrEnum):
    NONE = "none"  # no loose mention and no v2 entity match (HN query noise)
    LOOSE = "loose"  # loose mention, fails the v2 entity match
    STRICT = "strict"  # passes the v2 entity match


TIER_ORDER: tuple[Tier, ...] = (Tier.STRICT, Tier.LOOSE, Tier.NONE)


# --------------------------------------------------------------------------- tiers


def assign_tier(article: Article, company: Company) -> Tier:
    """Tier from features alone (no labels)."""
    from newsrel.entities import loose_mention, strict_match

    if strict_match(article, company, "v2").matched:
        return Tier.STRICT
    if loose_mention(article, company):
        return Tier.LOOSE
    return Tier.NONE


def assign_tiers(pairs: Iterable[CandidatePair], watchlist: Sequence[Company]) -> dict[str, Tier]:
    by_id = {c.company_id: c for c in watchlist}
    out: dict[str, Tier] = {}
    for p in pairs:
        if p.company_id not in by_id:
            raise ValueError(f"pair {p.pair_id}: unknown company {p.company_id!r}")
        out[p.pair_id] = assign_tier(p.article, by_id[p.company_id])
    return out


# --------------------------------------------------------------------------- leakage

RULES: tuple[str, ...] = ("article_id", "url", "title_exact", "title_tokens", "title_ngram")


def content_tokens(title: str) -> frozenset[str]:
    return frozenset(t for t in normalize_title(title).split() if t not in _STOPWORDS)


def char_ngrams(title: str, n: int = NGRAM) -> frozenset[str]:
    s = normalize_title(title)
    if not s:
        return frozenset()
    if len(s) < n:
        return frozenset({s})
    return frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def _url_keys(a: Article) -> set[str]:
    keys = {a.url, a.canonical_url}
    for u in (a.url, a.canonical_url):
        with contextlib.suppress(ValueError):
            keys.add(canonicalize_url(u))
    return {k for k in keys if k}


class _SetIndex:
    """Inverted index for exact Jaccard against many small sets (golden is ~360 items)."""

    def __init__(self, sets: Sequence[frozenset[str]]) -> None:
        self.sizes = [len(s) for s in sets]
        self.post: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(sets):
            for g in s:
                self.post[g].append(i)

    def best(self, q: frozenset[str]) -> tuple[float, int]:
        """(max Jaccard, golden index); (0.0, -1) if nothing shares an element."""
        if not q:
            return 0.0, -1
        inter: Counter[int] = Counter()
        for g in q:
            inter.update(self.post.get(g, ()))
        best, arg = 0.0, -1
        for i, k in inter.items():
            j = k / (len(q) + self.sizes[i] - k)
            if j > best or (j == best and 0 <= i < arg):
                best, arg = j, i
        return best, arg


@dataclass(frozen=True)
class LeakageMatch:
    article_id: str
    rule: str  # first rule hit, in RULES order
    rules: tuple[str, ...]  # every rule hit
    golden_article_id: str


class GoldenIndex:
    """All overlap checks against a fixed set of golden articles."""

    def __init__(self, golden: Iterable[Article]) -> None:
        uniq = {a.article_id: a for a in golden}
        self.articles = [uniq[k] for k in sorted(uniq)]
        self.ids = {a.article_id: a.article_id for a in self.articles}
        self.urls: dict[str, str] = {}
        self.exact: dict[str, str] = {}
        for a in self.articles:
            for k in _url_keys(a):
                self.urls.setdefault(k, a.article_id)
            nt = normalize_title(a.title)
            if nt:
                self.exact.setdefault(nt, a.article_id)
        self._tok_ok = [
            i for i, a in enumerate(self.articles) if len(content_tokens(a.title)) >= MIN_TOKENS
        ]
        self._tok = _SetIndex([content_tokens(self.articles[i].title) for i in self._tok_ok])
        self._gram = _SetIndex([char_ngrams(a.title) for a in self.articles])

    def token_similarity(self, title: str) -> tuple[float, str | None]:
        toks = content_tokens(title)
        if len(toks) < MIN_TOKENS:
            return 0.0, None
        score, i = self._tok.best(toks)
        return (score, self.articles[self._tok_ok[i]].article_id) if i >= 0 else (0.0, None)

    def check(self, a: Article) -> LeakageMatch | None:
        hits: list[tuple[str, str]] = []
        if a.article_id in self.ids:
            hits.append(("article_id", a.article_id))
        for k in sorted(_url_keys(a)):
            if k in self.urls:
                hits.append(("url", self.urls[k]))
                break
        nt = normalize_title(a.title)
        if nt and nt in self.exact:
            hits.append(("title_exact", self.exact[nt]))
        score, gid = self.token_similarity(a.title)
        if gid is not None and score >= TOKEN_JACCARD:
            hits.append(("title_tokens", gid))
        gscore, gi = self._gram.best(char_ngrams(a.title))
        if gi >= 0 and gscore >= NGRAM_JACCARD:
            hits.append(("title_ngram", self.articles[gi].article_id))
        if not hits:
            return None
        hits.sort(key=lambda h: RULES.index(h[0]))
        return LeakageMatch(
            a.article_id, hits[0][0], tuple(dict.fromkeys(r for r, _ in hits)), hits[0][1]
        )


def load_golden_articles(path: Path | None = None) -> list[Article]:
    """Read ``data/golden/golden.jsonl``. This is the only place distill code reads golden data."""
    if path is None:
        from newsrel.config import resolve_root

        path = resolve_root() / "data" / "golden" / "golden.jsonl"
    from newsrel.evals.golden import load_golden

    return [g.article for g in load_golden(path)]


@dataclass
class LeakageReport:
    golden_articles: int
    pool_pairs_in: int
    pool_pairs_dropped: int
    pool_articles_dropped: int
    dropped_by_rule: dict[str, int]  # pairs, attributed to the first rule hit
    hit_by_rule: dict[str, int]  # pairs, counted under every rule hit
    post_filter_overlaps: dict[str, int]
    near_misses: list[dict[str, object]] = field(default_factory=lambda: [])

    def to_json(self) -> dict[str, object]:
        return {
            "golden_articles": self.golden_articles,
            "pool_pairs_in": self.pool_pairs_in,
            "pool_pairs_dropped": self.pool_pairs_dropped,
            "pool_articles_dropped": self.pool_articles_dropped,
            "dropped_by_rule": self.dropped_by_rule,
            "hit_by_rule": self.hit_by_rule,
            "post_filter_overlaps": self.post_filter_overlaps,
            "near_miss_band": [NEAR_MISS_LOW, TOKEN_JACCARD],
            "near_misses": self.near_misses,
        }


def find_overlaps(
    pairs: Iterable[CandidatePair], golden: Iterable[Article]
) -> dict[str, list[str]]:
    """Independent re-check: pair_ids that still overlap golden, per rule (rules with hits only)."""
    idx = GoldenIndex(golden)
    out: dict[str, list[str]] = defaultdict(list)
    for p in pairs:
        m = idx.check(p.article)
        if m:
            for r in m.rules:
                out[r].append(p.pair_id)
    return {r: sorted(v) for r, v in out.items()}


def assert_no_overlap(pairs: Iterable[CandidatePair], golden: Iterable[Article]) -> None:
    found = find_overlaps(pairs, golden)
    if found:
        summary = {r: len(v) for r, v in found.items()}
        raise AssertionError(f"leakage: pairs still overlap the golden set: {summary}")


def leakage_filter(
    pairs: Sequence[CandidatePair], golden: Sequence[Article]
) -> tuple[list[CandidatePair], LeakageReport]:
    """Drop every pair whose article matches any golden article (any company), then verify.

    Raises AssertionError if the post-filter check still finds an overlap.
    """
    idx = GoldenIndex(golden)
    verdict: dict[str, LeakageMatch | None] = {}
    near: dict[str, dict[str, object]] = {}
    for p in sorted(pairs, key=lambda p: p.pair_id):
        a = p.article
        if a.article_id in verdict:
            continue
        m = idx.check(a)
        verdict[a.article_id] = m
        if m is None:
            score, gid = idx.token_similarity(a.title)
            if gid is not None and NEAR_MISS_LOW <= score < TOKEN_JACCARD:
                g = next(x for x in idx.articles if x.article_id == gid)
                near[a.article_id] = {
                    "article_id": a.article_id,
                    "title": a.title,
                    "golden_title": g.title,
                    "token_jaccard": round(score, 4),
                }
    kept: list[CandidatePair] = []
    by_rule: Counter[str] = Counter()
    hit_rule: Counter[str] = Counter()
    for p in pairs:
        m = verdict[p.article.article_id]
        if m is None:
            kept.append(p)
        else:
            by_rule[m.rule] += 1
            hit_rule.update(m.rules)
    post = find_overlaps(kept, golden)
    report = LeakageReport(
        golden_articles=len(idx.articles),
        pool_pairs_in=len(pairs),
        pool_pairs_dropped=len(pairs) - len(kept),
        pool_articles_dropped=sum(1 for v in verdict.values() if v is not None),
        dropped_by_rule={r: by_rule.get(r, 0) for r in RULES},
        hit_by_rule={r: hit_rule.get(r, 0) for r in RULES},
        post_filter_overlaps={r: len(post.get(r, ())) for r in RULES},
        near_misses=sorted(
            near.values(), key=lambda d: (-float(str(d["token_jaccard"])), str(d["article_id"]))
        ),
    )
    if post:
        raise AssertionError(f"leakage filter left overlaps: {report.post_filter_overlaps}")
    return kept, report


def dedup_pool(pairs: Sequence[CandidatePair]) -> list[CandidatePair]:
    """Existing URL-then-title article dedup; pairs of dropped duplicates are removed.
    Output sorted by pair_id."""
    seen: dict[str, CandidatePair] = {}
    for p in pairs:
        if p.pair_id in seen:
            raise ValueError(f"duplicate pair_id in pool: {p.pair_id}")
        seen[p.pair_id] = p
    arts = {p.article.article_id: p.article for p in pairs}
    kept, _ = dedup_articles(arts.values())
    keep_ids = {a.article_id for a in kept}
    return sorted((p for p in pairs if p.article.article_id in keep_ids), key=lambda p: p.pair_id)


# --------------------------------------------------------------------------- sampling


def _rank(seed: int, salt: str, key: str) -> int:
    h = hashlib.sha256(f"{seed}|{salt}|{key}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def _pick(items: Iterable[CandidatePair], k: int, seed: int, salt: str) -> list[CandidatePair]:
    ranked = sorted(items, key=lambda p: (_rank(seed, salt, p.pair_id), p.pair_id))
    return ranked[: max(k, 0)]


def _pick_mixed(
    items: Sequence[CandidatePair], k: int, seed: int, salt: str, rss_share: float
) -> list[CandidatePair]:
    """Take k items: RSS up to floor(rss_share*k), HN for the rest, topping up from whichever
    source still has items if the other runs dry."""
    k = min(k, len(items))
    rss = [p for p in items if p.article.source == SourceKind.RSS]
    hn = [p for p in items if p.article.source != SourceKind.RSS]
    n_rss = min(len(rss), int(rss_share * k))
    take = _pick(rss, n_rss, seed, f"{salt}|rss") + _pick(hn, k - n_rss, seed, f"{salt}|hn")
    if len(take) < k:
        chosen = {p.pair_id for p in take}
        rest = [p for p in rss if p.pair_id not in chosen]
        take += _pick(rest, k - len(take), seed, f"{salt}|topup")
    return take


def water_fill(
    avail: Mapping[str, int], q: int, ceiling: int, seed: int, salt: str
) -> dict[str, int]:
    """Per-key quotas summing to min(q, capacity), each <= min(avail, ceiling): keys with fewer
    items contribute everything; the remainder goes to keys hash-ranked first."""
    cap = {k: min(v, ceiling) for k, v in avail.items()}
    q = min(q, sum(cap.values()))
    level = 0
    while sum(min(v, level + 1) for v in cap.values()) <= q and level < ceiling:
        level += 1
    quotas = {k: min(v, level) for k, v in cap.items()}
    rem = q - sum(quotas.values())
    eligible = sorted(
        (k for k, v in cap.items() if v > level), key=lambda k: (_rank(seed, salt, k), k)
    )
    for k in eligible[:rem]:
        quotas[k] += 1
    return quotas


def tier_targets(n: int) -> dict[Tier, int]:
    strict = int(n * TIER_SHARES["strict"])
    loose = int(n * TIER_SHARES["loose"])
    return {Tier.STRICT: strict, Tier.LOOSE: loose, Tier.NONE: n - strict - loose}


def _capacity(by_tier: Mapping[Tier, Sequence[CandidatePair]], strict_cap: int) -> dict[Tier, int]:
    per_company = Counter(p.company_id for p in by_tier.get(Tier.STRICT, ()))
    return {
        Tier.STRICT: sum(min(v, strict_cap) for v in per_company.values()),
        Tier.LOOSE: len(by_tier.get(Tier.LOOSE, ())),
        Tier.NONE: len(by_tier.get(Tier.NONE, ())),
    }


def allocate_tiers(n: int, capacity: Mapping[Tier, int]) -> dict[Tier, int]:
    """Targets (60/15/25) capped by capacity; any shortfall goes to tiers with spare capacity in
    the order strict, loose, none."""
    quota = {t: min(v, capacity.get(t, 0)) for t, v in tier_targets(n).items()}
    short = n - sum(quota.values())
    for t in TIER_ORDER:
        if short <= 0:
            break
        add = min(short, capacity.get(t, 0) - quota[t])
        quota[t] += add
        short -= add
    return quota


def sample_pairs(
    pairs: Sequence[CandidatePair],
    tiers: Mapping[str, Tier],
    *,
    n: int,
    seed: int,
    strict_company_cap: int = STRICT_COMPANY_CAP,
    rss_share: float = RSS_TIER_SHARE,
) -> tuple[list[CandidatePair], dict[Tier, int]]:
    """Seeded tiered draw. Returns (sample sorted by pair_id, per-tier quota actually used).

    Quotas 60/15/25 (shortfalls shift to other tiers); within strict, per-company water-filling
    capped at ``strict_company_cap`` and RSS up to 40% of each company's draw; within loose, RSS up
    to 40%; none is a plain draw. Independent of input order.
    """
    ids = [p.pair_id for p in pairs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate pair_id in input")
    by_tier: dict[Tier, list[CandidatePair]] = defaultdict(list)
    for p in sorted(pairs, key=lambda p: p.pair_id):
        by_tier[tiers[p.pair_id]].append(p)
    quotas = allocate_tiers(n, _capacity(by_tier, strict_company_cap))

    chosen: list[CandidatePair] = []
    by_company: dict[str, list[CandidatePair]] = defaultdict(list)
    for p in by_tier.get(Tier.STRICT, ()):
        by_company[p.company_id].append(p)
    cq = water_fill(
        {c: len(v) for c, v in by_company.items()},
        quotas[Tier.STRICT],
        strict_company_cap,
        seed,
        "co",
    )
    for c in sorted(by_company):
        chosen += _pick_mixed(by_company[c], cq.get(c, 0), seed, f"strict|{c}", rss_share)
    chosen += _pick_mixed(by_tier.get(Tier.LOOSE, []), quotas[Tier.LOOSE], seed, "loose", rss_share)
    chosen += _pick(by_tier.get(Tier.NONE, []), quotas[Tier.NONE], seed, "none")
    return sorted(chosen, key=lambda p: p.pair_id), quotas


# --------------------------------------------------------------------------- split, weights


def temporal_split(
    pairs: Iterable[CandidatePair], val_start: datetime = VAL_START
) -> dict[str, str]:
    """pair_id -> "val" if the article is dated at or after ``val_start``, else "train".
    Undated articles are rejected: they cannot be placed in time."""
    out: dict[str, str] = {}
    for p in pairs:
        d = p.article.published_at
        if d is None:
            raise ValueError(f"pair {p.pair_id}: undated article cannot be split temporally")
        out[p.pair_id] = "val" if d >= val_start else "train"
    return out


def importance_weights(
    pool_counts: Mapping[str, int], sample_counts: Mapping[str, int]
) -> dict[str, float]:
    """w(tier) = pool_share / sample_share, for tiers present in the sample. With these weights
    sum_i w_i == len(sample) and the weighted tier mix equals the pool's."""
    pool_total = sum(pool_counts.values())
    sample_total = sum(sample_counts.values())
    if pool_total == 0 or sample_total == 0:
        raise ValueError("empty pool or sample")
    return {
        t: (pool_counts.get(t, 0) / pool_total) / (c / sample_total)
        for t, c in sorted(sample_counts.items())
        if c > 0
    }


@dataclass
class SampleResult:
    pairs: list[CandidatePair]
    tiers: dict[str, Tier]  # sampled pairs only
    split: dict[str, str]
    tier_weights: dict[str, float]
    pool_counts: dict[str, int]
    sample_counts: dict[str, int]
    tier_quotas: dict[str, int]
    pool_pairs: int
    dropped: dict[str, int]
    leakage: LeakageReport

    def pair_weights(self) -> dict[str, float]:
        return {pid: self.tier_weights[t.value] for pid, t in self.tiers.items()}

    def weights_json(self) -> dict[str, object]:
        return {
            "tier_weights": self.tier_weights,
            "pool_counts": self.pool_counts,
            "sample_counts": self.sample_counts,
            "tier_quotas": self.tier_quotas,
            "pair_tier": {k: v.value for k, v in sorted(self.tiers.items())},
        }


def build_sample(
    pool: Sequence[CandidatePair],
    golden: Sequence[Article],
    watchlist: Sequence[Company],
    *,
    n: int = DEFAULT_N,
    seed: int = DEFAULT_SEED,
    window_start: datetime | None = WINDOW_START,
    window_end: datetime | None = WINDOW_END,
    val_start: datetime = VAL_START,
    strict_company_cap: int = STRICT_COMPANY_CAP,
) -> SampleResult:
    """pool -> dedup -> leakage filter -> eligibility (dated, in window) -> tiers -> sample ->
    temporal split -> weights. ``golden`` is used only by the leakage filter; the split is carved
    from the filtered sample alone."""
    deduped = dedup_pool(pool)
    clean, leak = leakage_filter(deduped, golden)
    undated = [p for p in clean if p.article.published_at is None]
    eligible = [p for p in clean if p.article.published_at is not None]
    out_window = 0
    if window_start is not None or window_end is not None:
        inside: list[CandidatePair] = []
        for p in eligible:
            d = p.article.published_at
            assert d is not None
            if (window_start is not None and d < window_start) or (
                window_end is not None and d >= window_end
            ):
                out_window += 1
            else:
                inside.append(p)
        eligible = inside
    tiers = assign_tiers(eligible, watchlist)
    sample, quotas = sample_pairs(
        eligible, tiers, n=n, seed=seed, strict_company_cap=strict_company_cap
    )
    assert_no_overlap(sample, golden)
    split = temporal_split(sample, val_start)
    pool_counts = Counter(t.value for t in tiers.values())
    sample_tiers = {p.pair_id: tiers[p.pair_id] for p in sample}
    sample_counts = Counter(t.value for t in sample_tiers.values())
    weights = importance_weights(pool_counts, sample_counts) if sample else {}
    return SampleResult(
        pairs=sample,
        tiers=sample_tiers,
        split=split,
        tier_weights=weights,
        pool_counts={t.value: pool_counts.get(t.value, 0) for t in TIER_ORDER},
        sample_counts={t.value: sample_counts.get(t.value, 0) for t in TIER_ORDER},
        tier_quotas={t.value: v for t, v in quotas.items()},
        pool_pairs=len(eligible),
        dropped={
            "duplicate_articles": len(pool) - len(deduped),
            "leakage": leak.pool_pairs_dropped,
            "undated": len(undated),
            "outside_window": out_window,
        },
        leakage=leak,
    )


def _dumps(obj: object) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def write_sample(result: SampleResult, out_dir: Path) -> None:
    """pairs.jsonl, split.json, weights.json, leakage_report.json under ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pairs.jsonl").write_text(
        "".join(p.model_dump_json() + "\n" for p in result.pairs), encoding="utf-8"
    )
    (out_dir / "split.json").write_text(_dumps(result.split), encoding="utf-8")
    (out_dir / "weights.json").write_text(_dumps(result.weights_json()), encoding="utf-8")
    report = result.leakage.to_json() | {"dropped": result.dropped}
    (out_dir / "leakage_report.json").write_text(_dumps(report), encoding="utf-8")


def load_pool(path: Path) -> list[CandidatePair]:
    return [
        CandidatePair.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
