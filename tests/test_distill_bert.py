"""ModernBERT backend with a tiny fake model and tokenizer (no weights, no network)."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from evalkit import pair, watchlist  # noqa: E402
from newsrel.distill import predictions  # noqa: E402
from newsrel.distill.backends import bert  # noqa: E402
from newsrel.evals.labels import LABEL_COLUMNS  # noqa: E402
from newsrel.models import Category  # noqa: E402

N_CAT = len(Category)


class FakeTok:
    pad_token_id = 0

    def __call__(self, a: list[str], b: list[str], **_: Any) -> dict[str, list[list[int]]]:
        return {
            "input_ids": [
                [1, *[2 + sum(map(ord, w)) % 60 for w in f"{x} {y}".split()][:40]]
                for x, y in zip(a, b, strict=True)
            ]
        }

    def save_pretrained(self, d: Path) -> None:
        (Path(d) / "tokenizer.json").write_text("{}")


class FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.emb = torch.nn.Embedding(64, 8)
        self.head = torch.nn.Linear(8, N_CAT)

    def forward(self, input_ids: Any, attention_mask: Any) -> Any:
        m = attention_mask.unsqueeze(-1).float()
        pooled = (self.emb(input_ids) * m).sum(1) / m.sum(1)
        return SimpleNamespace(logits=self.head(pooled))

    def save_pretrained(self, d: Path) -> None:
        Path(d).mkdir(parents=True, exist_ok=True)
        safetensors_torch.save_file(self.state_dict(), str(Path(d) / "model.safetensors"))


def fake_load_tokenizer(source: str) -> FakeTok:
    return FakeTok()


def fake_load_model(source: str) -> FakeModel:
    m = FakeModel()
    f = Path(source) / "model.safetensors"
    if f.is_file():
        m.load_state_dict(safetensors_torch.load_file(str(f)))
    return m


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(bert, "_load_tokenizer", fake_load_tokenizer)
    monkeypatch.setattr(bert, "_load_model", fake_load_model)
    monkeypatch.setattr(bert, "_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(bert, "load_watchlist", watchlist)
    pairs = [pair(i, ["acme", "nimbus", "volt"][i % 3]) for i in range(1, 61)]
    d = tmp_path / "data" / "distill"
    (d / "teacher").mkdir(parents=True)
    (d / "pairs.jsonl").write_text("".join(p.model_dump_json() + "\n" for p in pairs[:48]))
    split = {p.pair_id: "val" if i >= 36 else "train" for i, p in enumerate(pairs[:48])}
    (d / "split.json").write_text(json.dumps(split))
    tier = {p.pair_id: "strict" for p in pairs[:48]}
    (d / "weights.json").write_text(
        json.dumps({"tier_weights": {"strict": 0.5}, "pair_tier": tier})
    )
    with (d / "teacher" / "labels_T.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(LABEL_COLUMNS), lineterminator="\n")
        w.writeheader()
        for i, p in enumerate(pairs[:48]):
            cat = "product_business" if i % 2 == 0 else "passing_mention"
            w.writerow(
                {"pair_id": p.pair_id, "category": cat, "confidence": "high", "rationale": "x"}
            )
    g = tmp_path / "data" / "golden"
    g.mkdir(parents=True)
    (g / "pairs.jsonl").write_text("".join(p.model_dump_json() + "\n" for p in pairs[48:]))
    return tmp_path


def test_train_writes_valid_predictions_and_manifest(root: Path) -> None:
    out = bert.train("mbert-base", seeds=[0, 1], epochs=2, root=root)
    assert out["headline_seed"] in (0, 1)
    for seed in (0, 1):
        rows = predictions.read_predictions(
            root / "evals" / "students" / f"mbert-base.s{seed}.jsonl"
        )
        assert len(rows) == 12 and {r.seed for r in rows} == {seed}
        assert rows[0].train_n == 36 and len(rows[0].weights_sha) == 64
        assert (root / "artifacts/distill/mbert-base" / f"val_predictions.s{seed}.jsonl").is_file()
        meta = json.loads((root / f"artifacts/distill/mbert-base/s{seed}/meta.json").read_text())
        assert meta["best_epoch"] in (1, 2) and meta["train_seconds"] >= 0
    manifest = json.loads((root / "evals/students/manifest.json").read_text())
    metas = [
        json.loads((root / f"artifacts/distill/mbert-base/s{s}/meta.json").read_text())
        for s in (0, 1)
    ]
    best = max(metas, key=lambda m: m["val_weighted_f1"])
    assert manifest["headline_seeds"]["mbert-base"] == best["seed"]
    discovered = predictions.discover(root / "evals" / "students")
    assert discovered is not None and discovered.headline_seed["mbert-base"] == best["seed"]


def test_predict_reloads_saved_weights(root: Path) -> None:
    bert.train("mbert-base", seeds=[0], epochs=1, root=root)
    first = (root / "evals/students/mbert-base.s0.jsonl").read_text()
    (root / "evals/students/mbert-base.s0.jsonl").unlink()
    out = bert.predict("mbert-base", "golden", root=root)
    again = predictions.read_predictions(out)
    old = [json.loads(x) for x in first.splitlines()]
    assert [r.category.value for r in again] == [o["category"] for o in old]


def test_smoke_limit_never_touches_evals(root: Path) -> None:
    bert.train("mbert-base", limit=10, epochs=1, root=root)
    assert not (root / "evals").exists()
    assert (root / "artifacts/distill/mbert-base/smoke/mbert-base.s0.jsonl").is_file()
