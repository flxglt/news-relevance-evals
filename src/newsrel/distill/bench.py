"""Latency/throughput bench and learning-curve runner for the students (backend-agnostic).

`run_bench` loads each trained student from `artifacts/distill/` and scores the golden *pairs*
(never labels) to measure, per student: batch-1 p50/p95 latency (after warm-up, tokenization and
feature building included), throughput at the backend's natural batch size, peak memory, plus
package versions and a hardware string. Result: `evals/students/bench.json`

    {"schema": 1, "hardware": {...}, "versions": {...},
     "models": {"<alias>": {"s_per_1k_pairs": float,            # read by the eval report
                            "latency_ms_p50": float, "latency_ms_p95": float,
                            "throughput_pairs_per_s": float, "batch_size": int,
                            "n_pairs": int, "warmup": int, "seed": int | null,
                            "weights_sha": str | null, "train_seconds": float | null,
                            "peak_memory_mb": {...}}}}

`run_curve` trains on nested, stratified subsets of `train` (500/1K/2K/all) and writes golden
predictions to `evals/students/curve/<alias>.n<N>.s<seed>.jsonl` (what `report.py` reads).

Heavy imports live in the backends and are loaded lazily here, so this module stays light.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import platform
import resource
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from newsrel.config import load_watchlist, resolve_root
from newsrel.distill.predictions import StudentPrediction, write_predictions
from newsrel.distill.threshold import best_threshold, emit_category, p_relevant
from newsrel.evals.labels import is_relevant
from newsrel.models import CandidatePair, Category

WARMUP = 20
CURVE_SIZES: tuple[int | None, ...] = (500, 1000, 2000, None)  # None = all train labels
CURVE_STUDENTS = ("mbert-base", "tfidf-lr")
CURVE_SEEDS = (0, 1, 2)
CATEGORIES: tuple[Category, ...] = tuple(Category)
_BACKEND_MODULE = {
    "tfidf-lr": "tfidf",
    "mbert-base": "bert",
    "mbert-large": "bert",
    "qwen-zeroshot": "qwen_mlx",
    "qwen-lora": "qwen_mlx",
}
_PACKAGES = (
    "torch",
    "transformers",
    "scikit-learn",
    "numpy",
    "scipy",
    "mlx",
    "mlx-lm",
    "safetensors",
    "joblib",
)


def _backend(alias: str) -> Any:
    if alias not in _BACKEND_MODULE:
        raise ValueError(f"unknown student {alias!r}; one of {sorted(_BACKEND_MODULE)}")
    return importlib.import_module(f"newsrel.distill.backends.{_BACKEND_MODULE[alias]}")


# ---- inference handles ------------------------------------------------------------------------
@dataclass
class Handle:
    """A loaded student: `score(pairs)` runs full inference (features/tokenization included)."""

    alias: str
    score: Callable[[Sequence[CandidatePair]], object]
    natural_batch: int
    seed: int | None = None
    weights_sha: str | None = None
    train_seconds: float | None = None
    device_memory: Callable[[], dict[str, float]] = field(default=lambda: {})
    reset_memory: Callable[[], None] = field(default=lambda: None)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _headline_seed(root: Path, alias: str, available: Sequence[int]) -> int:
    mpath = root / "evals" / "students" / "manifest.json"
    if mpath.is_file():
        seed = _read_json(mpath).get("headline_seeds", {}).get(alias)
        if seed is not None and int(seed) in available:
            return int(seed)
    return min(available)


def _torch_memory() -> tuple[Callable[[], dict[str, float]], Callable[[], None]]:
    def mem() -> dict[str, float]:
        torch: Any = importlib.import_module("torch")  # optional `distill` group; not in CI
        out: dict[str, float] = {}
        if torch.backends.mps.is_available():
            out["mps_driver_allocated"] = torch.mps.driver_allocated_memory() / 2**20
            out["mps_current_allocated"] = torch.mps.current_allocated_memory() / 2**20
        return out

    return mem, lambda: None


def _mlx_memory() -> tuple[Callable[[], dict[str, float]], Callable[[], None]]:
    def peak() -> float:
        mx: Any = importlib.import_module("mlx.core")  # optional `distill` group; not in CI
        fn = getattr(mx, "get_peak_memory", None) or mx.metal.get_peak_memory
        return float(fn())

    def reset() -> None:
        mx: Any = importlib.import_module("mlx.core")
        fn = getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory
        fn()

    return (lambda: {"mlx_peak": peak() / 2**20}), reset


def load_handle(alias: str, root: Path) -> Handle:
    """Load the trained model for `alias` from `artifacts/distill/` (headline seed if several)."""
    be = _backend(alias)
    art = root / "artifacts" / "distill" / alias
    if alias == "tfidf-lr":
        joblib: Any = importlib.import_module("joblib")
        meta = _read_json(art / "meta.json")
        model = joblib.load(art / "model.joblib")
        watchlist = load_watchlist()
        by_id = {c.company_id: c for c in watchlist}

        def score_tfidf(pairs: Sequence[CandidatePair]) -> object:
            texts = [be._text(p, by_id, watchlist) for p in pairs]
            return model.proba(texts, [be._flags(p, by_id) for p in pairs])

        return Handle(alias, score_tfidf, 64, meta.get("seed"), meta.get("weights_sha"))
    if alias in ("mbert-base", "mbert-large"):
        dirs = {int(d.name[1:]): d for d in art.glob("s[0-9]*") if (d / "meta.json").is_file()}
        if not dirs:
            raise FileNotFoundError(f"no trained seeds under {art}")
        seed = _headline_seed(root, alias, sorted(dirs))
        meta = _read_json(dirs[seed] / "meta.json")
        spec = be.SPECS[alias]
        device = be._device()
        tok = be._load_tokenizer(str(dirs[seed]))
        model = be._load_model(str(dirs[seed])).to(device)
        pad_id = int(tok.pad_token_id)
        by_id = {c.company_id: c for c in load_watchlist()}

        def score_bert(pairs: Sequence[CandidatePair]) -> object:
            ids = be._encode(tok, pairs, by_id)
            return be._probs(model, ids, pad_id, device, spec.eval_batch)

        mem, reset = _torch_memory()
        return Handle(
            alias,
            score_bert,
            int(spec.eval_batch),
            seed,
            meta.get("weights_sha"),
            meta.get("train_seconds"),
            mem,
            reset,
        )
    if alias in ("qwen-zeroshot", "qwen-lora"):
        paths = be.Paths(root)
        if alias == "qwen-lora":
            seeds = be._trained_seeds(paths)
            if not seeds:
                raise FileNotFoundError(f"no trained adapters under {paths.artifacts(alias)}")
            qseed: int | None = _headline_seed(root, alias, seeds)
        else:
            qseed = None
        meta = _read_json(paths.artifacts(alias, qseed) / "meta.json")
        prompter = be._prompter(alias, load_watchlist())
        scorer = be._make_scorer(alias, paths, qseed, prompter)

        def score_qwen(pairs: Sequence[CandidatePair]) -> object:
            return [be.softmax_probs(scorer.logprobs(prompter.user(p))) for p in pairs]

        mem, reset = _mlx_memory()
        return Handle(
            alias,
            score_qwen,
            1,  # one pair per call; the shared-prefix KV cache is what makes it fast
            qseed,
            meta.get("weights_sha"),
            meta.get("train_seconds"),
            mem,
            reset,
        )
    raise ValueError(f"unknown student {alias!r}")


# ---- measurement ------------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        raise ValueError("no values")
    s = sorted(values)
    k = (len(s) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / 2**20 if sys.platform == "darwin" else raw / 1024  # bytes vs KiB


def measure(
    handle: Handle,
    pairs: Sequence[CandidatePair],
    *,
    warmup: int = WARMUP,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Batch-1 latency distribution and natural-batch throughput over `pairs`."""
    if not pairs:
        raise ValueError("no golden pairs")
    handle.reset_memory()
    for i in range(warmup):
        handle.score([pairs[i % len(pairs)]])
    lat: list[float] = []
    for p in pairs:
        t0 = clock()
        handle.score([p])
        lat.append((clock() - t0) * 1000.0)
    b = max(1, handle.natural_batch)
    t0 = clock()
    for s in range(0, len(pairs), b):
        handle.score(pairs[s : s + b])
    wall = max(clock() - t0, 1e-9)
    mem = {"process_rss": _rss_mb()} | {k: round(v, 1) for k, v in handle.device_memory().items()}
    mem["process_rss"] = round(mem["process_rss"], 1)
    return {
        "s_per_1k_pairs": round(wall / len(pairs) * 1000.0, 4),
        "latency_ms_p50": round(percentile(lat, 50), 3),
        "latency_ms_p95": round(percentile(lat, 95), 3),
        "throughput_pairs_per_s": round(len(pairs) / wall, 3),
        "batch_size": b,
        "n_pairs": len(pairs),
        "warmup": warmup,
        "seed": handle.seed,
        "weights_sha": handle.weights_sha,
        "train_seconds": handle.train_seconds,
        "peak_memory_mb": mem,
    }


def hardware() -> dict[str, Any]:
    out: dict[str, Any] = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    if sys.platform == "darwin":
        for key, name in (("machdep.cpu.brand_string", "cpu"), ("hw.memsize", "memory_bytes")):
            try:
                v = subprocess.run(
                    ["sysctl", "-n", key], capture_output=True, text=True, timeout=5, check=True
                ).stdout.strip()
                out[name] = int(v) if name == "memory_bytes" else v
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
    out["description"] = (
        f"{out.get('cpu', platform.processor() or platform.machine())}, "
        f"{round(out['memory_bytes'] / 2**30)} GB"
        if "memory_bytes" in out
        else str(out.get("cpu", platform.processor() or platform.machine()))
    )
    return out


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for pkg in _PACKAGES:
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def golden_pairs(root: Path) -> list[CandidatePair]:
    """Golden *pairs* only; the label files are never opened."""
    from newsrel.distill import data

    return sorted(data.load_pool(root / "data" / "golden" / "pairs.jsonl"), key=lambda p: p.pair_id)


def run_bench(
    students: Sequence[str],
    *,
    root: Path | None = None,
    warmup: int = WARMUP,
    loader: Callable[[str, Path], Handle] = load_handle,
) -> Path:
    """Bench each trained student and merge the results into `evals/students/bench.json`.

    Students without trained artifacts are skipped with a message; none benched is an error."""
    root = root or resolve_root()
    pairs = golden_pairs(root)
    out = root / "evals" / "students" / "bench.json"
    doc: dict[str, Any] = _read_json(out) if out.is_file() else {}
    models: dict[str, Any] = dict(doc.get("models", {}))
    done: list[str] = []
    for alias in students:
        try:
            handle = loader(alias, root)
        except FileNotFoundError as e:
            print(f"bench: skip {alias} ({e})")
            continue
        models[alias] = measure(handle, pairs, warmup=warmup)
        m = models[alias]
        print(
            f"bench: {alias} p50={m['latency_ms_p50']}ms p95={m['latency_ms_p95']}ms "
            f"{m['s_per_1k_pairs']} s/1K pairs (batch {m['batch_size']})"
        )
        done.append(alias)
        del handle
    if not done:
        raise FileNotFoundError("no trained student found to bench; run `newsrel distill train`")
    doc = {
        "schema": 1,
        "hardware": hardware(),
        "versions": versions(),
        "models": dict(sorted(models.items())),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"bench: wrote {out}")
    return out


# ---- learning curve ---------------------------------------------------------------------------
def nested_subsets(
    labels: dict[str, Category], sizes: Sequence[int | None], seed: int
) -> dict[int, list[str]]:
    """Nested, stratified subsets of pair ids. Each class is shuffled by a seeded hash; ids are
    then ordered by their relative position in their class (stratified interleave), so every
    prefix is both nested in the larger ones and close to the class proportions.
    Keys are the actual sizes (`None` -> all)."""
    by_class: dict[Category, list[str]] = {}
    for pid, cat in labels.items():
        by_class.setdefault(cat, []).append(pid)

    def h(pid: str) -> str:
        return hashlib.sha256(f"{seed}:{pid}".encode()).hexdigest()

    keyed: list[tuple[float, str, str]] = []
    for ids in by_class.values():
        ranked = sorted(ids, key=h)
        keyed += [((i + 0.5) / len(ranked), h(pid), pid) for i, pid in enumerate(ranked)]
    order = [pid for _k, _h, pid in sorted(keyed)]
    return {n: order[:n] for n in {len(order) if s is None else min(s, len(order)) for s in sizes}}


def _curve_path(root: Path, alias: str, n: int, seed: int) -> Path:
    return root / "evals" / "students" / "curve" / f"{alias}.n{n}.s{seed}.jsonl"


def _sha_ids(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def run_curve(
    students: Sequence[str] = CURVE_STUDENTS,
    *,
    sizes: Sequence[int | None] = CURVE_SIZES,
    seeds: Sequence[int] = CURVE_SEEDS,
    root: Path | None = None,
    epochs: int | None = None,
    resume: bool = True,
) -> list[Path]:
    """Train each student on nested subsets and write golden predictions for every
    (size, seed). The `val` split, hyperparameters (C, lr) and epoch count are those of the
    full-size run; the threshold is re-chosen on `val` per run. Golden labels are never read."""
    root = root or resolve_root()
    written: list[Path] = []
    for alias in students:
        if alias not in ("tfidf-lr", "mbert-base", "mbert-large"):
            raise ValueError(f"learning curve supports tfidf-lr and the encoders, not {alias!r}")
        for seed in seeds:
            runner = _curve_tfidf if alias == "tfidf-lr" else _curve_bert
            written += runner(alias, root, sizes, seed, epochs, resume)
    return written


def _curve_tfidf(
    alias: str,
    root: Path,
    sizes: Sequence[int | None],
    seed: int,
    epochs: int | None,
    resume: bool,
) -> list[Path]:
    del epochs
    be = _backend(alias)
    paths = be.Paths(root)
    meta = _read_json(paths.artifacts / "meta.json")
    pairs, split, weights, labels = be.load_training(paths)
    watchlist = load_watchlist()
    by_id = {c.company_id: c for c in watchlist}
    tr = {p.pair_id: p for p in pairs if split[p.pair_id] == "train"}
    va = [p for p in pairs if split[p.pair_id] == "val"]
    gold = golden_pairs(root)
    subsets = nested_subsets({k: labels[k] for k in tr}, sizes, seed)

    def prep(ps: Sequence[CandidatePair]) -> tuple[list[str], list[list[float]]]:
        return [be._text(p, by_id, watchlist) for p in ps], [be._flags(p, by_id) for p in ps]

    x_va, f_va = prep(va)
    x_g, f_g = prep(gold)
    y_va = [is_relevant(labels[p.pair_id]) for p in va]
    w_va = [weights[p.pair_id] for p in va]
    out: list[Path] = []
    for n, ids in sorted(subsets.items()):
        path = _curve_path(root, alias, n, seed)
        out.append(path)
        if resume and path.is_file():
            continue
        sel = [tr[i] for i in sorted(ids)]
        x, f = prep(sel)
        model = be.Model(float(meta["C"]))
        model.fit(x, f, [CATEGORIES.index(labels[p.pair_id]) for p in sel])
        p_val = [p_relevant(pr) for pr in model.proba(x_va, f_va)]
        thr, _f1 = best_threshold(y_va, p_val, w_va)
        probs = model.proba(x_g, f_g)
        _write_curve(path, alias, gold, probs, seed, thr, len(sel), meta, _sha_ids(ids))
        print(f"curve: {alias} n={n} s{seed} -> {path}")
    return out


def _curve_bert(
    alias: str,
    root: Path,
    sizes: Sequence[int | None],
    seed: int,
    epochs: int | None,
    resume: bool,
) -> list[Path]:
    be = _backend(alias)
    spec = be.SPECS[alias]
    paths = be.Paths(root, alias)
    full_meta = _headline_meta(be, paths, root)
    lr_file = paths.artifacts / "lr.json"
    lr = float(_read_json(lr_file)["lr"]) if lr_file.is_file() else float(spec.default_lr)
    n_epochs = epochs or int(full_meta.get("epochs", spec.epochs))
    pairs, split, weights, labels = be.load_training(be._tfidf_paths(paths))
    by_id = {c.company_id: c for c in load_watchlist()}
    tr = {p.pair_id: p for p in pairs if split[p.pair_id] == "train"}
    va = [p for p in pairs if split[p.pair_id] == "val"]
    gold = golden_pairs(root)
    subsets = nested_subsets({k: labels[k] for k in tr}, sizes, seed)
    pending = {
        n: ids
        for n, ids in sorted(subsets.items())
        if not (resume and _curve_path(root, alias, n, seed).is_file())
    }
    out = [_curve_path(root, alias, n, seed) for n in sorted(subsets)]
    if not pending:
        return out
    device = be._device()
    tok = be._load_tokenizer(spec.hf)
    pad_id = int(tok.pad_token_id)
    ids_va = be._encode(tok, va, by_id)
    ids_g = be._encode(tok, gold, by_id)
    y_va = [is_relevant(labels[p.pair_id]) for p in va]
    w_va = [weights[p.pair_id] for p in va]
    for n, ids in pending.items():
        sel = [tr[i] for i in sorted(ids)]
        model = be._load_model(spec.hf)
        res = be._fit(
            spec,
            model,
            pad_id,
            device,
            seed=seed,
            lr=lr,
            epochs=n_epochs,
            ids_tr=be._encode(tok, sel, by_id),
            y_tr=[CATEGORIES.index(labels[p.pair_id]) for p in sel],
            ids_va=ids_va,
            y_va=y_va,
            w_va=w_va,
            log=_log,
        )
        model.load_state_dict(res.state)
        probs = be._probs(model, ids_g, pad_id, device, spec.eval_batch)
        path = _curve_path(root, alias, n, seed)
        _write_curve(
            path, alias, gold, probs, seed, res.threshold, len(sel), full_meta, _sha_ids(ids)
        )
        print(f"curve: {alias} n={n} s{seed} best epoch {res.best_epoch} -> {path}")
        del model
        be._empty_cache(device)
    return out


def _log(msg: str) -> None:
    print(msg)


def _headline_meta(be: Any, paths: Any, root: Path) -> dict[str, Any]:
    dirs = {
        int(d.name[1:]): d for d in paths.artifacts.glob("s[0-9]*") if (d / "meta.json").is_file()
    }
    if not dirs:
        raise FileNotFoundError(f"no trained seeds under {paths.artifacts}")
    seed = _headline_seed(root, paths.alias, sorted(dirs))
    return _read_json(dirs[seed] / "meta.json")


def _write_curve(
    path: Path,
    alias: str,
    gold: Sequence[CandidatePair],
    probs: Sequence[dict[Category, float]],
    seed: int,
    threshold: float,
    train_n: int,
    meta: dict[str, Any],
    subset_sha: str,
) -> None:
    rows: list[StudentPrediction] = []
    for p, pr in zip(gold, probs, strict=True):
        cat, p_rel = emit_category(pr, threshold)
        rows.append(
            StudentPrediction(
                pair_id=p.pair_id,
                model=alias,
                seed=seed,
                category=cat,
                p_relevant=min(1.0, max(0.0, p_rel)),
                threshold=threshold,
                latency_ms=None,
                train_n=train_n,
                data_sha=str(meta["data_sha"]),
                weights_sha=subset_sha,
            )
        )
    write_predictions(path, rows)
