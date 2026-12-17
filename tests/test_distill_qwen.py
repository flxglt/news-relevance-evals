"""Qwen MLX backend with the model mocked: no mlx, no weights, no network."""

import csv
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from newsrel.config import load_watchlist
from newsrel.distill.backends import qwen_mlx as q
from newsrel.distill.predictions import read_predictions
from newsrel.models import Article, CandidatePair, Category, SourceKind

IDX = {c: i for i, c in enumerate(q.CATEGORIES)}


def _pair(i: int, title: str) -> CandidatePair:
    aid = f"{i:04d}"
    art = Article(
        article_id=aid,
        url=f"https://example.test/{aid}",
        canonical_url=f"https://example.test/{aid}",
        title=title,
        domain="example.test",
        published_at=datetime(2026, 12, 10, tzinfo=UTC),
        description=f"Description {i}",
        source=SourceKind.RSS,
        source_ref=aid,
        fetched_at=datetime(2026, 12, 17, tzinfo=UTC),
    )
    return CandidatePair(pair_id=f"{aid}:nvidia", article=art, company_id="nvidia")


class FakeScorer:
    """Sharp likelihoods keyed on the user prompt: 'launch' -> product_business, else passing."""

    calls = 0

    def logprobs(self, user: str) -> list[float]:
        type(self).calls += 1
        lp = [-12.0] * len(q.CATEGORIES)
        lp[IDX[Category.PRODUCT_BUSINESS if "launch" in user else Category.PASSING_MENTION]] = -0.5
        return lp


def _write_root(root: Path) -> list[CandidatePair]:
    train = [_pair(i, f"Nvidia launch {i}" if i % 2 else f"Notes {i}") for i in range(1, 13)]
    d = root / "data" / "distill"
    (d / "teacher").mkdir(parents=True)
    (root / "data" / "golden").mkdir(parents=True)
    (d / "pairs.jsonl").write_text("".join(p.model_dump_json() + "\n" for p in train))
    split = {p.pair_id: "val" if i % 3 == 0 else "train" for i, p in enumerate(train)}
    (d / "split.json").write_text(json.dumps(split))
    (d / "weights.json").write_text(
        json.dumps({"tier_weights": {"strict": 1.0}, "pair_tier": dict.fromkeys(split, "strict")})
    )
    with (d / "teacher" / "labels_T.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "category", "confidence", "rationale"])
        for i, p in enumerate(train, 1):
            cat = Category.PRODUCT_BUSINESS if i % 2 else Category.PASSING_MENTION
            w.writerow([p.pair_id, cat.value, "high", "x"])
    gold = [_pair(100 + i, f"Nvidia launch {i}" if i % 2 else f"Other {i}") for i in range(6)]
    (root / "data" / "golden" / "pairs.jsonl").write_text(
        "".join(p.model_dump_json() + "\n" for p in gold)
    )
    return gold


def test_softmax_probs_sums_to_one_over_14() -> None:
    probs = q.softmax_probs([-3.0 - i for i in range(14)])
    assert set(probs) == set(Category) and len(probs) == 14
    assert math.isclose(sum(probs.values()), 1.0)
    assert q.softmax_probs([-1.0] * 14)[Category.OTHER_NOT_RELEVANT] == pytest.approx(1 / 14)
    with pytest.raises(ValueError):
        q.softmax_probs([0.0] * 13)


def test_prompters() -> None:
    wl = load_watchlist()
    p = _pair(1, "Nvidia launches a chip")
    zs, compact = q.ZeroShotPrompter(wl), q.CompactPrompter(wl)
    assert "# Rubric" in zs.system and "exactly one category id" in zs.system
    assert "Published: 2026-12-10" in zs.user(p)
    assert all(c.value in compact.system for c in Category)
    assert "2026" not in compact.user(p)  # no date in the compact student input
    assert len(compact.system) < 900


def test_zeroshot_train_predict_with_mocked_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gold = _write_root(tmp_path)
    seen: list[Any] = []

    def fake_make(alias: str, paths: Any, seed: int | None, prompter: Any) -> FakeScorer:
        seen.append((alias, seed))
        return FakeScorer()

    monkeypatch.setattr(q, "_make_scorer", fake_make)
    monkeypatch.setattr(q, "_model_revision", lambda: "test-rev")
    meta = q.train("qwen-zeroshot", root=tmp_path)
    assert meta["val_weighted_f1"] == pytest.approx(1.0)
    assert 0.0 < meta["threshold"] <= 1.0 and meta["train_n"] == 0
    # nothing under the real data dir, golden labels never created or read
    assert not (tmp_path / "data" / "golden" / "golden.jsonl").exists()

    (out,) = q.predict("qwen-zeroshot", "golden", root=tmp_path)
    assert out == tmp_path / "evals" / "students" / "qwen-zeroshot.jsonl"
    rows = read_predictions(out)  # validates category/threshold consistency
    assert [r.pair_id for r in rows] == sorted(p.pair_id for p in gold)
    by_title = {p.pair_id: p.article.title for p in gold}
    for r in rows:
        assert (r.category == Category.PRODUCT_BUSINESS) == ("launch" in by_title[r.pair_id])
        assert 0.0 <= r.p_relevant <= 1.0 and r.latency_ms is not None
    assert seen == [("qwen-zeroshot", None)] * 2


def test_lora_predict_needs_trained_adapter(tmp_path: Path) -> None:
    _write_root(tmp_path)
    with pytest.raises(FileNotFoundError):
        q.predict("qwen-lora", "golden", root=tmp_path)


def test_unknown_student(tmp_path: Path) -> None:
    _write_root(tmp_path)
    with pytest.raises(ValueError):
        q.predict("qwen-nope", "golden", root=tmp_path)
