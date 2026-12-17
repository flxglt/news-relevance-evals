"""ModernBERT students (`mbert-base`, `mbert-large`), fine-tuned on PyTorch MPS.

Recipe (docs/distill-plan.md): sequence pair (company text, item text), 14-way category head,
max 256 tokens, dynamic padding, AdamW (weight decay 0.01), 10% warmup then linear decay, fp32,
sdpa attention, no torch.compile. Training loss is plain cross-entropy; the importance weights
are used only on the validation split, to pick the epoch and the relevance threshold.

Selection uses the training-validation split only: per run the best epoch by weighted val F1
(threshold searched on the same epoch's val `p_rel`), per alias the best seed by that F1 (the
headline seed, written to `evals/students/manifest.json`), and with `sweep` the best learning rate
on seed 0. The golden labels are never read; golden *pairs* are only scored.

Layout (root = repo root or the `root` argument):
  artifacts/distill/<alias>/lr.json                  learning rate chosen by the sweep
  artifacts/distill/<alias>/s<seed>/                 best-epoch weights (HF dir), meta.json
  artifacts/distill/<alias>/val_predictions.s<seed>.jsonl
  artifacts/distill/logs/<alias>.log                 progress log
  evals/students/<alias>.s<seed>.jsonl               golden predictions
  evals/students/manifest.json                       {"headline_seeds": {alias: seed}}
A `limit` (smoke) run writes everything under artifacts/distill/<alias>/smoke/ instead, and never
touches evals/students or the manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812

from newsrel.config import load_watchlist, resolve_root
from newsrel.distill import data, features
from newsrel.distill.backends.tfidf import load_training
from newsrel.distill.predictions import StudentPrediction, write_predictions
from newsrel.distill.threshold import best_threshold, emit_category, p_relevant
from newsrel.evals.labels import is_relevant
from newsrel.models import CandidatePair, Category, Company

CATEGORIES: tuple[Category, ...] = tuple(Category)
MAX_LEN = 256
WEIGHT_DECAY = 0.01
WARMUP = 0.1
MAX_GRAD_NORM = 1.0


@dataclass(frozen=True)
class Spec:
    hf: str
    lrs: tuple[float, ...]
    default_lr: float
    epochs: int
    batch: int
    accum: int
    eval_batch: int


SPECS: dict[str, Spec] = {
    "mbert-base": Spec("answerdotai/ModernBERT-base", (3e-5, 5e-5, 8e-5), 5e-5, 4, 32, 1, 64),
    "mbert-large": Spec("answerdotai/ModernBERT-large", (1e-5, 2e-5, 3e-5), 2e-5, 3, 16, 2, 32),
}

Log = Callable[[str], None]


# ---- seams (patched in unit tests) ------------------------------------------------------------
def _load_tokenizer(source: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(source)


def _load_model(source: str) -> Any:
    """`source` is a hub id or a local directory written by `save_pretrained`."""
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=len(CATEGORIES),
        attn_implementation="sdpa",
        reference_compile=False,
    )


def _device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _empty_cache(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.empty_cache()


# ---- paths / io -------------------------------------------------------------------------------
@dataclass(frozen=True)
class Paths:
    root: Path
    alias: str

    @property
    def distill(self) -> Path:
        return self.root / "data" / "distill"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts" / "distill" / self.alias

    @property
    def logs(self) -> Path:
        return self.root / "artifacts" / "distill" / "logs"

    @property
    def students(self) -> Path:
        return self.root / "evals" / "students"

    def base(self, *, smoke: bool) -> Path:
        return self.artifacts / "smoke" if smoke else self.artifacts


def _sha(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        with p.open("rb") as fh:
            while chunk := fh.read(1 << 22):
                h.update(chunk)
    return h.hexdigest()


def _logger(path: Path) -> Log:
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return log


# ---- encoding ---------------------------------------------------------------------------------
def _encode(tok: Any, pairs: Sequence[CandidatePair], by_id: dict[str, Company]) -> list[list[int]]:
    """Token ids of (company text, item text) per pair, truncated to MAX_LEN, unpadded."""
    inputs = [features.build_input(p.article, by_id[p.company_id]) for p in pairs]
    enc = tok(
        [i.company_text for i in inputs],
        [i.item_text for i in inputs],
        truncation=True,
        max_length=MAX_LEN,
    )
    return [list(ids) for ids in enc["input_ids"]]


def _batch(
    ids: Sequence[Sequence[int]], idx: Sequence[int], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(ids[i]) for i in idx)
    x = torch.full((len(idx), width), pad_id, dtype=torch.long)
    m = torch.zeros((len(idx), width), dtype=torch.long)
    for r, i in enumerate(idx):
        x[r, : len(ids[i])] = torch.tensor(ids[i], dtype=torch.long)
        m[r, : len(ids[i])] = 1
    return x.to(device), m.to(device)


@torch.inference_mode()
def _probs(
    model: Any, ids: Sequence[Sequence[int]], pad_id: int, device: torch.device, batch: int
) -> list[dict[Category, float]]:
    """Softmax over the 14 categories per row, in input order (length-sorted batches)."""
    model.eval()
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    out: list[dict[Category, float] | None] = [None] * len(ids)
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        x, m = _batch(ids, idx, pad_id, device)
        p = F.softmax(model(input_ids=x, attention_mask=m).logits.float(), dim=-1).cpu().tolist()
        for i, row in zip(idx, p, strict=True):
            out[i] = {c: float(row[j]) for j, c in enumerate(CATEGORIES)}
    return [o for o in out if o is not None]


# ---- training ---------------------------------------------------------------------------------
@dataclass
class RunResult:
    lr: float
    seed: int
    best_epoch: int
    val_f1: float
    threshold: float
    val_p_rel: list[float]
    state: dict[str, torch.Tensor]  # best-epoch weights, on CPU
    train_seconds: float
    epoch_f1: list[float]


def _fit(
    spec: Spec,
    model: Any,
    pad_id: int,
    device: torch.device,
    *,
    seed: int,
    lr: float,
    epochs: int,
    ids_tr: Sequence[Sequence[int]],
    y_tr: Sequence[int],
    ids_va: Sequence[Sequence[int]],
    y_va: Sequence[bool],
    w_va: Sequence[float],
    log: Log,
) -> RunResult:
    from transformers import get_linear_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model.to(device)
    no_decay = ("bias", "norm")
    named = list(model.named_parameters())
    groups = [
        {
            "params": [p for n, p in named if not any(k in n.lower() for k in no_decay)],
            "weight_decay": WEIGHT_DECAY,
        },
        {
            "params": [p for n, p in named if any(k in n.lower() for k in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    opt = torch.optim.AdamW(groups, lr=lr)
    micro_per_epoch = math.ceil(len(ids_tr) / spec.batch)
    steps_per_epoch = math.ceil(micro_per_epoch / spec.accum)
    total = steps_per_epoch * epochs
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * total), total)
    y_all = torch.tensor(list(y_tr), dtype=torch.long)

    best: RunResult | None = None
    epoch_f1: list[float] = []
    step = 0
    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(ids_tr)))
        rng.shuffle(order)
        micro = [order[i : i + spec.batch] for i in range(0, len(order), spec.batch)]
        loss_sum, loss_n = 0.0, 0
        t_log = time.perf_counter()
        for g in range(0, len(micro), spec.accum):
            chunk = micro[g : g + spec.accum]
            for idx in chunk:
                x, m = _batch(ids_tr, idx, pad_id, device)
                logits = model(input_ids=x, attention_mask=m).logits.float()
                loss = F.cross_entropy(logits, y_all[idx].to(device))
                (loss / len(chunk)).backward()
                loss_sum += float(loss.item())
                loss_n += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == total:
                dt = time.perf_counter() - t_log
                done_in_log = 10 if step % 10 == 0 else step % 10
                s_step = dt / done_in_log
                log(
                    f"  lr={lr:g} s{seed} ep{ep}/{epochs} step {step}/{total} "
                    f"loss={loss_sum / max(loss_n, 1):.4f} {s_step:.2f}s/step "
                    f"({1 / s_step:.2f} it/s) eta={(total - step) * s_step / 60:.1f}min"
                )
                t_log = time.perf_counter()
        # epoch evaluation on val (weighted F1 at the best threshold)
        probs = _probs(model, ids_va, pad_id, device, spec.eval_batch)
        p_rel = [p_relevant(p) for p in probs]
        t, f1 = best_threshold(y_va, p_rel, w_va)
        epoch_f1.append(f1)
        log(f"  lr={lr:g} s{seed} epoch {ep}: val weighted F1={f1:.4f} threshold={t:.4f}")
        if best is None or f1 > best.val_f1:
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best = RunResult(lr, seed, ep, f1, t, p_rel, state, 0.0, [])
        _empty_cache(device)
    assert best is not None
    best.train_seconds = time.perf_counter() - t_start
    best.epoch_f1 = epoch_f1
    return best


def _rows(
    alias: str,
    pairs: Sequence[CandidatePair],
    probs: Sequence[dict[Category, float]],
    latencies: Sequence[float | None],
    *,
    seed: int,
    threshold: float,
    train_n: int,
    data_sha: str,
    weights_sha: str,
) -> list[StudentPrediction]:
    rows: list[StudentPrediction] = []
    for p, pr, ms in zip(pairs, probs, latencies, strict=True):
        cat, p_rel = emit_category(pr, threshold)
        rows.append(
            StudentPrediction(
                pair_id=p.pair_id,
                model=alias,
                seed=seed,
                category=cat,
                p_relevant=min(1.0, max(0.0, p_rel)),
                threshold=threshold,
                latency_ms=ms,
                train_n=train_n,
                data_sha=data_sha,
                weights_sha=weights_sha,
            )
        )
    return rows


def _score_bs1(
    model: Any, ids: Sequence[Sequence[int]], pad_id: int, device: torch.device
) -> tuple[list[dict[Category, float]], list[float]]:
    """One pair per forward pass (the latency the eval reports); one warm-up pass first."""
    _probs(model, ids[:1], pad_id, device, 1)
    probs: list[dict[Category, float]] = []
    lat: list[float] = []
    for i in range(len(ids)):
        t0 = time.perf_counter()
        probs += _probs(model, ids[i : i + 1], pad_id, device, 1)
        if device.type == "mps":
            torch.mps.synchronize()
        lat.append((time.perf_counter() - t0) * 1000.0)
    return probs, lat


def _golden_pairs(root: Path) -> list[CandidatePair]:
    """Golden *pairs* only (no labels are read)."""
    return sorted(data.load_pool(root / "data" / "golden" / "pairs.jsonl"), key=lambda p: p.pair_id)


def _save_run(
    out_dir: Path, model: Any, tok: Any, state: dict[str, torch.Tensor], meta: dict[str, Any]
) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(state)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    weights = out_dir / "model.safetensors"
    meta = meta | {"weights_sha": _sha(weights)}
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    return str(meta["weights_sha"])


def _seed_dirs(paths: Paths) -> dict[int, Path]:
    out: dict[int, Path] = {}
    if paths.artifacts.is_dir():
        for d in paths.artifacts.glob("s[0-9]*"):
            if (d / "meta.json").is_file():
                out[int(d.name[1:])] = d
    return dict(sorted(out.items()))


def _update_manifest(paths: Paths, log: Log) -> int | None:
    """Headline seed = best val weighted F1 among the trained seeds (val only)."""
    best: tuple[float, int] | None = None
    for seed, d in _seed_dirs(paths).items():
        f1 = float(json.loads((d / "meta.json").read_text(encoding="utf-8"))["val_weighted_f1"])
        if best is None or f1 > best[0]:
            best = (f1, seed)
    if best is None:
        return None
    mpath = paths.students / "manifest.json"
    manifest: dict[str, Any] = {}
    if mpath.is_file():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    seeds: dict[str, int] = {str(k): int(v) for k, v in manifest.get("headline_seeds", {}).items()}
    seeds[paths.alias] = best[1]
    manifest["headline_seeds"] = dict(sorted(seeds.items()))
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    log(f"{paths.alias}: headline seed {best[1]} (val weighted F1 {best[0]:.4f}) -> {mpath}")
    return best[1]


def train(
    student: str = "mbert-base",
    seeds: list[int] | None = None,
    sweep: bool = False,
    limit: int | None = None,
    epochs: int | None = None,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    """Fine-tune on `train`; pick lr (with `sweep`, on seed 0), epoch and threshold on `val`; write
    weights, val predictions, golden predictions and the manifest's headline seed."""
    if student not in SPECS:
        raise ValueError(f"unknown student {student!r}; one of {sorted(SPECS)}")
    spec = SPECS[student]
    smoke = limit is not None
    paths = Paths(root or resolve_root(), student)
    log = _logger(paths.logs / f"{student}{'.smoke' if smoke else ''}.log")
    seed_list = seeds or [0]
    n_epochs = epochs or spec.epochs

    watchlist = load_watchlist()
    by_id = {c.company_id: c for c in watchlist}
    pairs, split, weights, labels = load_training(_tfidf_paths(paths))
    tr = [p for p in pairs if split[p.pair_id] == "train"]
    va = [p for p in pairs if split[p.pair_id] == "val"]
    if limit is not None:
        tr = tr[:limit]
    if not tr or not va:
        raise ValueError(f"need train and val rows, got {len(tr)} / {len(va)}")
    y_tr = [CATEGORIES.index(labels[p.pair_id]) for p in tr]
    y_va = [is_relevant(labels[p.pair_id]) for p in va]
    w_va = [weights[p.pair_id] for p in va]
    data_sha = _sha(paths.distill / "pairs.jsonl", paths.distill / "teacher" / "labels_T.csv")

    device = _device()
    tok = _load_tokenizer(spec.hf)
    pad_id = int(tok.pad_token_id)
    ids_tr = _encode(tok, tr, by_id)
    ids_va = _encode(tok, va, by_id)
    gold = _golden_pairs(paths.root)
    ids_gold = _encode(tok, gold, by_id)
    log(
        f"{student}: device={device} train_n={len(tr)} val_n={len(va)} golden_pairs={len(gold)} "
        f"epochs={n_epochs} batch={spec.batch}x{spec.accum} seeds={seed_list} sweep={sweep}"
    )

    base = paths.base(smoke=smoke)
    lr_file = paths.artifacts / "lr.json"
    sweep_log: dict[str, float] = {}
    first: RunResult | None = None
    if sweep:
        for lr in spec.lrs:
            model = _load_model(spec.hf)
            r = _fit(
                spec,
                model,
                pad_id,
                device,
                seed=seed_list[0],
                lr=lr,
                epochs=n_epochs,
                ids_tr=ids_tr,
                y_tr=y_tr,
                ids_va=ids_va,
                y_va=y_va,
                w_va=w_va,
                log=log,
            )
            sweep_log[f"{lr:g}"] = r.val_f1
            log(f"{student}: sweep lr={lr:g} best epoch {r.best_epoch} val F1={r.val_f1:.4f}")
            if first is None or r.val_f1 > first.val_f1:
                first = r
            del model
            _empty_cache(device)
        assert first is not None
        lr_use = first.lr
        if not smoke:
            lr_file.parent.mkdir(parents=True, exist_ok=True)
            lr_file.write_text(
                json.dumps({"lr": lr_use, "sweep_val_f1": sweep_log}, indent=1) + "\n"
            )
    elif not smoke and lr_file.is_file():
        lr_use = float(json.loads(lr_file.read_text(encoding="utf-8"))["lr"])
    else:
        lr_use = spec.default_lr
    log(f"{student}: using lr={lr_use:g}")

    summaries: list[dict[str, Any]] = []
    for seed in seed_list:
        if first is not None and seed == first.seed and first.lr == lr_use:
            result, model = first, _load_model(spec.hf)
        else:
            model = _load_model(spec.hf)
            result = _fit(
                spec,
                model,
                pad_id,
                device,
                seed=seed,
                lr=lr_use,
                epochs=n_epochs,
                ids_tr=ids_tr,
                y_tr=y_tr,
                ids_va=ids_va,
                y_va=y_va,
                w_va=w_va,
                log=log,
            )
        meta: dict[str, Any] = {
            "alias": student,
            "hf_model": spec.hf,
            "seed": seed,
            "lr": result.lr,
            "epochs": n_epochs,
            "best_epoch": result.best_epoch,
            "epoch_val_f1": result.epoch_f1,
            "threshold": result.threshold,
            "val_weighted_f1": result.val_f1,
            "train_n": len(tr),
            "val_n": len(va),
            "train_seconds": round(result.train_seconds, 1),
            "device": str(device),
            "batch": spec.batch,
            "accum": spec.accum,
            "max_len": MAX_LEN,
            "sweep_val_f1": sweep_log,
            "data_sha": data_sha,
            "torch": torch.__version__,
        }
        weights_sha = _save_run(base / f"s{seed}", model, tok, result.state, meta)
        meta["weights_sha"] = weights_sha
        # predictions from the in-memory best-epoch model
        model.to(device)
        val_probs = _probs(model, ids_va, pad_id, device, spec.eval_batch)
        common: dict[str, Any] = {
            "seed": seed,
            "threshold": result.threshold,
            "train_n": len(tr),
            "data_sha": data_sha,
            "weights_sha": weights_sha,
        }
        write_predictions(
            base / f"val_predictions.s{seed}.jsonl",
            _rows(student, va, val_probs, [None] * len(va), **common),
        )
        g_probs, g_lat = _score_bs1(model, ids_gold, pad_id, device)
        g_path = (
            base / f"{student}.s{seed}.jsonl"
            if smoke
            else paths.students / f"{student}.s{seed}.jsonl"
        )
        write_predictions(g_path, _rows(student, gold, g_probs, g_lat, **common))
        log(
            f"{student} s{seed}: best epoch {result.best_epoch}/{n_epochs} val F1="
            f"{result.val_f1:.4f} t={result.threshold:.4f} train {result.train_seconds:.0f}s "
            f"-> {g_path}"
        )
        summaries.append(meta)
        del model
        _empty_cache(device)
    headline = None if smoke else _update_manifest(paths, log)
    return {"alias": student, "runs": summaries, "headline_seed": headline}


def _tfidf_paths(paths: Paths) -> Any:
    """`load_training` only needs a `.distill` directory."""
    from newsrel.distill.backends.tfidf import Paths as TfidfPaths

    return TfidfPaths(paths.root)


def predict(
    student: str = "mbert-base", set_name: str = "golden", *, root: Path | None = None
) -> Path:
    """Re-score a pair set with the saved best-epoch weights of every trained seed. `golden` writes
    `evals/students/<alias>.s<seed>.jsonl` (batch size 1, latency recorded); `val` writes
    `artifacts/distill/<alias>/val_predictions.s<seed>.jsonl`. Returns the headline seed's file."""
    if student not in SPECS:
        raise ValueError(f"unknown student {student!r}; one of {sorted(SPECS)}")
    spec = SPECS[student]
    paths = Paths(root or resolve_root(), student)
    log = _logger(paths.logs / f"{student}.log")
    dirs = _seed_dirs(paths)
    if not dirs:
        raise FileNotFoundError(f"no trained seeds under {paths.artifacts}; run `distill train`")
    by_id = {c.company_id: c for c in load_watchlist()}
    if set_name == "golden":
        pairs = _golden_pairs(paths.root)
    elif set_name == "val":
        all_pairs, split, _, _ = load_training(_tfidf_paths(paths))
        pairs = sorted((p for p in all_pairs if split[p.pair_id] == "val"), key=lambda p: p.pair_id)
    else:
        raise ValueError(f"unknown set {set_name!r}; one of golden, val")
    device = _device()
    out_paths: dict[int, Path] = {}
    for seed, d in dirs.items():
        meta: dict[str, Any] = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        tok = _load_tokenizer(str(d))
        model = _load_model(str(d)).to(device)
        ids = _encode(tok, pairs, by_id)
        pad_id = int(tok.pad_token_id)
        if set_name == "golden":
            probs, lat = _score_bs1(model, ids, pad_id, device)
            out = paths.students / f"{student}.s{seed}.jsonl"
            lats: list[float | None] = list(lat)
        else:
            probs = _probs(model, ids, pad_id, device, spec.eval_batch)
            out = paths.artifacts / f"val_predictions.s{seed}.jsonl"
            lats = [None] * len(pairs)
        rows = _rows(
            student,
            pairs,
            probs,
            lats,
            seed=seed,
            threshold=float(meta["threshold"]),
            train_n=int(meta["train_n"]),
            data_sha=str(meta["data_sha"]),
            weights_sha=str(meta["weights_sha"]),
        )
        write_predictions(out, rows)
        log(f"{student} s{seed}: wrote {len(rows)} {set_name} predictions -> {out}")
        out_paths[seed] = out
        del model
        _empty_cache(device)
    headline = _update_manifest(paths, log) if set_name == "golden" else None
    return out_paths[headline] if headline in out_paths else next(iter(out_paths.values()))
