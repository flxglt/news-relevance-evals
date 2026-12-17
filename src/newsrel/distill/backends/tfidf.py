"""TF-IDF + multinomial logistic regression student (`tfidf-lr`).

Reads the committed distill data (`data/distill/{pairs.jsonl,split.json,weights.json}` and the
merged teacher labels `teacher/labels_T.csv`), fits on `train`, selects C and the relevance
threshold on `val` only (importance-weighted F1), and writes predictions for the golden pairs
through `predictions.write_predictions`. The golden labels are never read.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from newsrel.config import load_watchlist, resolve_root
from newsrel.distill import data, features
from newsrel.distill.predictions import StudentPrediction, write_predictions
from newsrel.distill.threshold import best_threshold, emit_category, p_relevant
from newsrel.evals.labels import is_relevant, read_label_csv
from newsrel.models import CandidatePair, Category, Company

ALIAS = "tfidf-lr"
C_GRID = (0.5, 2.0, 8.0)
CATEGORIES: tuple[Category, ...] = tuple(Category)


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def distill(self) -> Path:
        return self.root / "data" / "distill"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts" / "distill" / ALIAS

    @property
    def students(self) -> Path:
        return self.root / "evals" / "students"


def _sha(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def _text(pair: CandidatePair, by_id: dict[str, Company], watchlist: list[Company]) -> str:
    company = by_id[pair.company_id]
    inp = features.build_input(pair.article, company, watchlist, masked=True)
    return inp.item_text


def _flags(pair: CandidatePair, by_id: dict[str, Company]) -> list[float]:
    f = features.flag_features(pair.article, by_id[pair.company_id])
    return [f[k] for k in features.FLAG_NAMES]


class Model:
    """Vectorizers + classifier. Picklable (joblib)."""

    def __init__(self, c: float) -> None:
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, lowercase=True)
        self.char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, lowercase=True
        )
        self.clf = LogisticRegression(C=c, max_iter=2000)
        self.c = c

    def _stack(self, texts: list[str], flags: list[list[float]], *, fit: bool) -> Any:
        if fit:
            w, ch = self.word.fit_transform(texts), self.char.fit_transform(texts)
        else:
            w, ch = self.word.transform(texts), self.char.transform(texts)
        return hstack([w, ch, csr_matrix(np.asarray(flags, dtype=float))]).tocsr()

    def fit(self, texts: list[str], flags: list[list[float]], y: list[int]) -> None:
        self.clf.fit(self._stack(texts, flags, fit=True), y)

    def proba(self, texts: list[str], flags: list[list[float]]) -> list[dict[Category, float]]:
        raw = self.clf.predict_proba(self._stack(texts, flags, fit=False))
        classes = [CATEGORIES[int(i)] for i in self.clf.classes_]
        return [
            {c: float(row[j]) for j, c in enumerate(classes)}
            | {c: 0.0 for c in CATEGORIES if c not in classes}
            for row in raw
        ]


def load_training(
    paths: Paths,
) -> tuple[list[CandidatePair], dict[str, str], dict[str, float], dict[str, Category]]:
    """pairs (sorted by pair_id), split, per-pair importance weights, teacher T labels."""
    d = paths.distill
    pairs = sorted(data.load_pool(d / "pairs.jsonl"), key=lambda p: p.pair_id)
    split: dict[str, str] = json.loads((d / "split.json").read_text(encoding="utf-8"))
    wj = json.loads((d / "weights.json").read_text(encoding="utf-8"))
    tier_w: dict[str, float] = wj["tier_weights"]
    weights = {pid: float(tier_w[t]) for pid, t in wj["pair_tier"].items()}
    labels = {k: v.category for k, v in read_label_csv(d / "teacher" / "labels_T.csv").items()}
    missing = [p.pair_id for p in pairs if p.pair_id not in labels]
    if missing:
        raise ValueError(f"{len(missing)} sampled pairs have no teacher label, e.g. {missing[:3]}")
    return pairs, split, weights, labels


def train(
    student: str = ALIAS,
    seeds: list[int] | None = None,
    sweep: bool = False,
    limit: int | None = None,
    epochs: int | None = None,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Fit on `train`, choose C and the threshold on `val`. `sweep` and `epochs` are accepted for
    CLI uniformity: the C grid always runs (it takes seconds) and there are no epochs.
    The model is deterministic, so only the first seed is used."""
    del sweep, epochs
    paths = Paths(root or resolve_root())
    seed = (seeds or [0])[0]
    watchlist = load_watchlist()
    by_id = {c.company_id: c for c in watchlist}
    pairs, split, weights, labels = load_training(paths)
    tr = [p for p in pairs if split[p.pair_id] == "train"]
    va = [p for p in pairs if split[p.pair_id] == "val"]
    if limit is not None:
        tr = tr[:limit]
    if not tr or not va:
        raise ValueError(f"need train and val rows, got {len(tr)} / {len(va)}")

    def prep(ps: list[CandidatePair]) -> tuple[list[str], list[list[float]]]:
        return [_text(p, by_id, watchlist) for p in ps], [_flags(p, by_id) for p in ps]

    x_tr, f_tr = prep(tr)
    x_va, f_va = prep(va)
    y_tr = [CATEGORIES.index(labels[p.pair_id]) for p in tr]
    y_va = [is_relevant(labels[p.pair_id]) for p in va]
    w_va = [weights[p.pair_id] for p in va]

    best: tuple[float, float, float, Model] | None = None  # (f1, c, t, model)
    for c in C_GRID:
        m = Model(c)
        m.fit(x_tr, f_tr, y_tr)
        p_rel = [p_relevant(pr) for pr in m.proba(x_va, f_va)]
        t, f1 = best_threshold(y_va, p_rel, w_va)
        if best is None or f1 > best[0]:
            best = (f1, c, t, m)
    assert best is not None
    f1, c, t, model = best
    paths.artifacts.mkdir(parents=True, exist_ok=True)
    model_path = paths.artifacts / "model.joblib"
    joblib.dump(model, model_path)
    meta: dict[str, Any] = {
        "alias": ALIAS,
        "seed": seed,
        "C": c,
        "threshold": t,
        "val_weighted_f1": f1,
        "train_n": len(tr),
        "val_n": len(va),
        "data_sha": _sha(paths.distill / "pairs.jsonl", paths.distill / "teacher" / "labels_T.csv"),
        "weights_sha": _sha(model_path),
    }
    (paths.artifacts / "meta.json").write_text(
        json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"{ALIAS}: C={c} threshold={t:.4f} val weighted F1={f1:.4f} train_n={len(tr)}")
    return meta


def _load_set(paths: Paths, set_name: str) -> list[CandidatePair]:
    if set_name == "golden":
        return data.load_pool(paths.root / "data" / "golden" / "pairs.jsonl")
    if set_name == "val":
        pairs, split, _, _ = load_training(paths)
        return [p for p in pairs if split[p.pair_id] == "val"]
    raise ValueError(f"unknown set {set_name!r}; one of golden, val")


def predict(student: str = ALIAS, set_name: str = "golden", *, root: Path | None = None) -> Path:
    """Score a pair set with the saved model. `golden` writes `evals/students/tfidf-lr.jsonl`
    (latency at batch size 1); `val` writes under `artifacts/`."""
    paths = Paths(root or resolve_root())
    meta: dict[str, Any] = json.loads((paths.artifacts / "meta.json").read_text(encoding="utf-8"))
    model: Model = joblib.load(paths.artifacts / "model.joblib")
    watchlist = load_watchlist()
    by_id = {c.company_id: c for c in watchlist}
    pairs = sorted(_load_set(paths, set_name), key=lambda p: p.pair_id)
    rows: list[StudentPrediction] = []
    for p in pairs:
        t0 = time.perf_counter()
        probs = model.proba([_text(p, by_id, watchlist)], [_flags(p, by_id)])[0]
        cat, p_rel = emit_category(probs, meta["threshold"])
        ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            StudentPrediction(
                pair_id=p.pair_id,
                model=ALIAS,
                seed=meta["seed"],
                category=cat,
                p_relevant=min(1.0, max(0.0, p_rel)),
                threshold=meta["threshold"],
                latency_ms=ms,
                train_n=meta["train_n"],
                data_sha=meta["data_sha"],
                weights_sha=meta["weights_sha"],
            )
        )
    out = (
        paths.students / f"{ALIAS}.jsonl"
        if set_name == "golden"
        else paths.artifacts / f"{set_name}_predictions.jsonl"
    )
    write_predictions(out, rows)
    print(f"{ALIAS}: wrote {len(rows)} predictions -> {out}")
    return out
