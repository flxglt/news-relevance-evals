import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from newsrel.config import load_watchlist
from newsrel.distill import features
from newsrel.models import Article, CandidatePair, Category, SourceKind

WATCHLIST = load_watchlist()
BY_ID = {c.company_id: c for c in WATCHLIST}
DATE = datetime(2026, 7, 14, 9, 30, tzinfo=UTC)


def art(
    title: str,
    desc: str | None = None,
    *,
    domain: str = "example.com",
    source: SourceKind = SourceKind.RSS,
    aid: str = "a1",
    when: datetime = DATE,
) -> Article:
    return Article(
        article_id=aid,
        url=f"https://{domain}/{aid}",
        canonical_url=f"https://{domain}/{aid}",
        title=title,
        domain=domain,
        published_at=when,
        description=desc,
        source=source,
        source_ref=aid,
        fetched_at=when,
    )


def test_masks_own_aliases_exec_aliases_and_other_companies() -> None:
    a = art("Jensen Huang says NVIDIA beats AMD; Lisa Su replies", "Nvidia and AMD at Computex")
    inp = features.build_input(a, BY_ID["nvidia"], WATCHLIST, masked=True)
    assert inp.item_text == (
        "headline: __CO__ says __CO__ beats __OTHER__; __OTHER__ replies | source: example.com"
        " | description: __CO__ and __OTHER__ at Computex"
    )


def test_case_sensitive_aliases_and_word_boundaries() -> None:
    nv = BY_ID["nvidia"]
    # "AMD" is case-sensitive and a different company here; "amd" lowercase is not a name.
    out = features.mask_text("amd chips, AMD chips, AMDGPU, nvidias", nv, WATCHLIST)
    assert out == "amd chips, __OTHER__ chips, AMDGPU, nvidias"
    # possessives mask; the own company wins over a shared term
    assert features.mask_text("Nvidia's GPUs", nv, WATCHLIST) == "__CO__'s GPUs"


def test_no_date_in_text_or_flags() -> None:
    a = art("NVIDIA ships", "desc")
    inp = features.build_input(a, BY_ID["nvidia"], WATCHLIST)
    blob = inp.pair_text + json.dumps(features.flag_features(a, BY_ID["nvidia"]))
    assert "2026" not in blob and "07-14" not in blob and "published" not in blob.lower()
    other = art("NVIDIA ships", "desc", when=datetime(2026, 12, 3, tzinfo=UTC))
    assert features.build_input(other, BY_ID["nvidia"]) == inp
    assert features.flag_features(other, BY_ID["nvidia"]) == features.flag_features(
        a, BY_ID["nvidia"]
    )


def test_unmasked_text_and_company_text() -> None:
    a = art("NVIDIA ships", None, domain="nvidia.com")
    inp = features.build_input(a, BY_ID["nvidia"])
    assert inp.item_text == "headline: NVIDIA ships | source: nvidia.com"
    assert inp.company_text.startswith("NVIDIA (NVDA), semiconductors. ")
    assert inp.pair_text == f"{inp.company_text} || {inp.item_text}"


def test_masked_requires_watchlist() -> None:
    with pytest.raises(ValueError):
        features.build_input(art("x"), BY_ID["nvidia"], masked=True)


def test_flags() -> None:
    nv = BY_ID["nvidia"]
    f = features.flag_features(art("NVIDIA ships a chip", "d", source=SourceKind.HN), nv)
    assert f == {
        "loose_mention": 1.0,
        "entity_match_v2": 1.0,
        "alias_in_headline": 1.0,
        "headline_starts_with_alias": 1.0,
        "has_description": 1.0,
        "is_hn": 1.0,
    }
    g = features.flag_features(art("Why the NVIDIA deal matters"), nv)
    assert g["alias_in_headline"] == 1.0 and g["headline_starts_with_alias"] == 0.0
    assert g["has_description"] == 0.0 and g["is_hn"] == 0.0
    h = features.flag_features(art("Cooking with olive oil", "pasta"), nv)
    assert not any(h[k] for k in ("loose_mention", "entity_match_v2", "alias_in_headline"))
    assert tuple(h) == features.FLAG_NAMES


def test_tfidf_backend_end_to_end_on_synthetic_fixtures(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")
    from newsrel.distill.backends import tfidf
    from newsrel.distill.predictions import read_predictions
    from newsrel.models import RELEVANT_CATEGORIES

    d = tmp_path / "data" / "distill"
    (d / "teacher").mkdir(parents=True)
    (tmp_path / "data" / "golden").mkdir(parents=True)

    def mk(i: int, rel: bool, val: bool) -> CandidatePair:
        month = 11 if val else 7
        title = f"NVIDIA announces new GPU launch {i}" if rel else f"Weekend recipes and pasta {i}"
        a = art(
            title,
            "product details" if rel else "dinner",
            aid=f"s{i:03d}",
            when=datetime(2026, month, 5, tzinfo=UTC),
        )
        return CandidatePair(pair_id=f"{a.article_id}:nvidia", article=a, company_id="nvidia")

    pairs = [mk(i, i % 2 == 0, i >= 40) for i in range(60)]
    (d / "pairs.jsonl").write_text("".join(p.model_dump_json() + "\n" for p in pairs))
    split = {p.pair_id: ("val" if i >= 40 else "train") for i, p in enumerate(pairs)}
    (d / "split.json").write_text(json.dumps(split))
    (d / "weights.json").write_text(
        json.dumps(
            {
                "tier_weights": {"strict": 1.0, "none": 2.0},
                "pair_tier": {
                    p.pair_id: ("strict" if i % 2 == 0 else "none") for i, p in enumerate(pairs)
                },
            }
        )
    )
    lines = ["pair_id,category,confidence,rationale"] + [
        f"{p.pair_id},{'product_business' if i % 2 == 0 else 'consumer_content'},high,r"
        for i, p in enumerate(pairs)
    ]
    (d / "teacher" / "labels_T.csv").write_text("\n".join(lines) + "\n")
    golden = [mk(100 + i, i % 2 == 0, True) for i in range(6)]
    (tmp_path / "data" / "golden" / "pairs.jsonl").write_text(
        "".join(p.model_dump_json() + "\n" for p in golden)
    )

    meta = tfidf.train(seeds=[0], root=tmp_path)
    assert meta["train_n"] == 40 and 0.0 <= meta["threshold"] <= 1.0
    out = tfidf.predict(set_name="golden", root=tmp_path)
    assert out == tmp_path / "evals" / "students" / "tfidf-lr.jsonl"
    rows = read_predictions(out)  # also checks category/threshold consistency
    assert len(rows) == 6 and {r.model for r in rows} == {"tfidf-lr"}
    by_id = {r.pair_id: r for r in rows}
    for i, p in enumerate(golden):
        assert (by_id[p.pair_id].category in RELEVANT_CATEGORIES) == (i % 2 == 0)
    assert Category.PRODUCT_BUSINESS in {r.category for r in rows}
