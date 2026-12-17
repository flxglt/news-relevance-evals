"""Bench + learning curve on a tiny synthetic TF-IDF fixture (no weights, no network)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from newsrel.distill import bench, predictions
from newsrel.distill.backends import tfidf
from newsrel.models import Article, CandidatePair, Category, SourceKind


def art(title: str, desc: str, *, aid: str, when: datetime) -> Article:
    return Article(
        article_id=aid,
        url=f"https://example.com/{aid}",
        canonical_url=f"https://example.com/{aid}",
        title=title,
        domain="example.com",
        published_at=when,
        description=desc,
        source=SourceKind.RSS,
        source_ref=aid,
        fetched_at=when,
    )


def _root(tmp_path: Path) -> Path:
    d = tmp_path / "data" / "distill"
    (d / "teacher").mkdir(parents=True)
    (tmp_path / "data" / "golden").mkdir(parents=True)

    def mk(i: int, rel: bool, val: bool) -> CandidatePair:
        a = art(
            f"NVIDIA announces new GPU launch {i}" if rel else f"Weekend recipes and pasta {i}",
            "product details" if rel else "dinner",
            aid=f"s{i:03d}",
            when=datetime(2026, 11 if val else 7, 5, tzinfo=UTC),
        )
        return CandidatePair(pair_id=f"{a.article_id}:nvidia", article=a, company_id="nvidia")

    pairs = [mk(i, i % 2 == 0, i >= 40) for i in range(60)]
    (d / "pairs.jsonl").write_text("".join(p.model_dump_json() + "\n" for p in pairs))
    (d / "split.json").write_text(
        json.dumps({p.pair_id: "val" if i >= 40 else "train" for i, p in enumerate(pairs)})
    )
    tiers = {p.pair_id: ("strict" if i % 2 == 0 else "none") for i, p in enumerate(pairs)}
    (d / "weights.json").write_text(
        json.dumps({"tier_weights": {"strict": 1.0, "none": 2.0}, "pair_tier": tiers})
    )
    (d / "teacher" / "labels_T.csv").write_text(
        "\n".join(
            ["pair_id,category,confidence,rationale"]
            + [
                f"{p.pair_id},{'product_business' if i % 2 == 0 else 'consumer_content'},high,r"
                for i, p in enumerate(pairs)
            ]
        )
        + "\n"
    )
    golden = [mk(100 + i, i % 2 == 0, True) for i in range(6)]
    (tmp_path / "data" / "golden" / "pairs.jsonl").write_text(
        "".join(p.model_dump_json() + "\n" for p in golden)
    )
    tfidf.train(seeds=[0], root=tmp_path)
    return tmp_path


def test_percentile() -> None:
    assert bench.percentile([1, 2, 3, 4, 5], 50) == 3
    assert bench.percentile([10.0], 95) == 10.0
    assert bench.percentile([0.0, 10.0], 95) == pytest.approx(9.5)


def test_nested_subsets_are_nested_and_stratified() -> None:
    labels = {f"a{i}": Category.PRODUCT_BUSINESS for i in range(60)} | {
        f"b{i}": Category.CONSUMER_CONTENT for i in range(20)
    }
    sub = bench.nested_subsets(labels, [20, 40, None], seed=0)
    assert sorted(sub) == [20, 40, 80]
    assert set(sub[20]) <= set(sub[40]) <= set(sub[80]) and len(set(sub[80])) == 80
    assert sum(i.startswith("b") for i in sub[20]) == 5  # 25 % of the pool
    assert sub[20] != bench.nested_subsets(labels, [20], seed=1)[20]


def test_bench_writes_report_compatible_json(tmp_path: Path) -> None:
    root = _root(tmp_path)
    out = bench.run_bench(["tfidf-lr", "mbert-base"], root=root, warmup=3)
    doc = json.loads(out.read_text())
    m = doc["models"]["tfidf-lr"]
    assert list(doc["models"]) == ["tfidf-lr"]  # untrained student skipped
    assert 0 < m["latency_ms_p50"] <= m["latency_ms_p95"]
    assert m["s_per_1k_pairs"] > 0 and m["n_pairs"] == 6 and m["batch_size"] == 64
    assert m["peak_memory_mb"]["process_rss"] > 0 and len(m["weights_sha"]) == 64
    assert doc["hardware"]["description"] and "scikit-learn" in doc["versions"]
    # predictions.discover reads s_per_1k_pairs from this file (needs a prediction file present)
    tfidf.predict(set_name="golden", root=root)
    files = predictions.discover(root / "evals" / "students")
    assert files is not None and files.s_per_1k_pairs["tfidf-lr"] == m["s_per_1k_pairs"]
    with pytest.raises(FileNotFoundError):
        bench.run_bench(["mbert-large"], root=root)


def test_curve_files_are_discoverable(tmp_path: Path) -> None:
    root = _root(tmp_path)
    paths = bench.run_curve(["tfidf-lr"], sizes=[10, 20, None], seeds=[0, 1], root=root)
    assert len(paths) == 6 and all(p.is_file() for p in paths)
    assert {p.name for p in paths} >= {"tfidf-lr.n10.s0.jsonl", "tfidf-lr.n40.s1.jsonl"}
    rows = predictions.read_predictions(root / "evals/students/curve/tfidf-lr.n20.s1.jsonl")
    assert len(rows) == 6 and rows[0].train_n == 20 and rows[0].seed == 1
    # resume: existing files are not rewritten
    before = paths[0].stat().st_mtime_ns
    bench.run_curve(["tfidf-lr"], sizes=[10, 20, None], seeds=[0, 1], root=root)
    assert paths[0].stat().st_mtime_ns == before
    # report-side loader accepts the layout
    predictions.write_predictions(
        root / "evals/students/tfidf-lr.jsonl",
        predictions.read_predictions(root / "evals/students/curve/tfidf-lr.n40.s0.jsonl"),
    )
    files = predictions.discover(root / "evals" / "students")
    assert files is not None and len(files.curve) == 6
