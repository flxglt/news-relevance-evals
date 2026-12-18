"""Qwen2.5-1.5B-Instruct students on MLX: `qwen-zeroshot` and `qwen-lora`.

Both score the 14 category ids by likelihood, not generation: each id (plus the end-of-turn
token) is a candidate completion, its token log-probs are summed, and a softmax over the 14 gives
the category distribution. `p_relevant` = sum over the 7 relevant categories, thresholded on the
training-validation split only. The golden labels are never read; golden inputs (titles) are read
for prediction only.

Prompt-cache reuse: the system prompt (the full rubric + watchlist for zero-shot, a compact task
statement for LoRA) is prefilled once into a KV cache. Per pair only the user turn is run on top
of it, then the cache is trimmed back. The 14 candidate completions run as one batch against a
tiled copy of the cache.

Artifacts: `artifacts/distill/qwen-zeroshot/meta.json`,
`artifacts/distill/qwen-lora/s<seed>/{adapters.safetensors,adapter_config.json,meta.json}`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from newsrel.config import load_watchlist, resolve_root
from newsrel.distill import data, features
from newsrel.distill.predictions import StudentPrediction, write_predictions
from newsrel.distill.threshold import best_threshold, emit_category, p_relevant
from newsrel.evals.labels import is_relevant, read_label_csv
from newsrel.llm.prompts import load_rubric, load_template, render_system, render_user
from newsrel.models import CandidatePair, Category, Company

ZEROSHOT = "qwen-zeroshot"
LORA = "qwen-lora"
MODEL_REPO = (
    "mlx-community/Qwen2.5-1.5B-Instruct-bf16"  # MLX conversion of Qwen/Qwen2.5-1.5B-Instruct
)
CATEGORIES: tuple[Category, ...] = tuple(Category)

LORA_KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]
LORA_CFG: dict[str, Any] = {"rank": 16, "scale": 2.0, "dropout": 0.05, "keys": LORA_KEYS}
LORA_LR = 1e-4
LORA_BATCH = 8
LORA_MICRO_BATCH = 2
LORA_EPOCHS = 2
LORA_EVAL_EVERY = 100
MAX_TOKENS = 512

_ZEROSHOT_SUFFIX = (
    "\n\n# Output format (overrides 'How to answer' above)\n\n"
    "Do not call any tool and do not write a rationale. Reply with exactly one category id from "
    "the closed set in the rubric, and nothing else."
)

COMPACT_SYSTEM = (
    "You decide whether a news item is relevant to a watchlist company, from metadata only "
    "(headline, source, description).\n"
    "Reply with exactly one category id and nothing else.\n"
    "Relevant: financial_results, strategy_ma, leadership_org, product_business, "
    "partnership_customer, legal_regulatory, operations_supply.\n"
    "Not relevant: passing_mention, market_commentary, consumer_content, wrong_entity, "
    "opinion_no_news, stale_rehash, other_not_relevant.\n"
    "A namesake of the company is wrong_entity; if the metadata shows no company-specific "
    "event, prefer a not-relevant category."
)


# ---- paths and data -------------------------------------------------------------------------


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def distill(self) -> Path:
        return self.root / "data" / "distill"

    def artifacts(self, alias: str, seed: int | None = None) -> Path:
        base = self.root / "artifacts" / "distill" / alias
        return base if seed is None else base / f"s{seed}"

    @property
    def students(self) -> Path:
        return self.root / "evals" / "students"


def _sha(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.read_bytes())
    return h.hexdigest()


def _sha_text(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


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


def _load_set(paths: Paths, set_name: str) -> list[CandidatePair]:
    if set_name == "golden":  # inputs only; labels live in golden.jsonl and are never opened
        return data.load_pool(paths.root / "data" / "golden" / "pairs.jsonl")
    if set_name == "val":
        pairs, split, _, _ = load_training(paths)
        return [p for p in pairs if split[p.pair_id] == "val"]
    raise ValueError(f"unknown set {set_name!r}; one of golden, val")


# ---- prompts --------------------------------------------------------------------------------


class Prompter(Protocol):
    system: str

    def user(self, pair: CandidatePair) -> str: ...


class ZeroShotPrompter:
    """The scorer's own system prompt (rubric + watchlist) and `render_user`, id-only output."""

    def __init__(self, watchlist: list[Company]) -> None:
        self._by_id = {c.company_id: c for c in watchlist}
        self.system = render_system(watchlist, load_rubric(), load_template()) + _ZEROSHOT_SUFFIX

    def user(self, pair: CandidatePair) -> str:
        return render_user(pair, self._by_id[pair.company_id])


class CompactPrompter:
    """~200-token prompt for LoRA: task statement + company profile + item (no date)."""

    system = COMPACT_SYSTEM

    def __init__(self, watchlist: list[Company]) -> None:
        self._by_id = {c.company_id: c for c in watchlist}

    def user(self, pair: CandidatePair) -> str:
        inp = features.build_input(pair.article, self._by_id[pair.company_id])
        return f"Company: {inp.company_text}\nItem: {inp.item_text}"[:1500]


def softmax_probs(logprobs: list[float]) -> dict[Category, float]:
    """Softmax over the 14 summed completion log-probs (CATEGORIES order). Sums to 1."""
    if len(logprobs) != len(CATEGORIES):
        raise ValueError(f"expected {len(CATEGORIES)} log-probs, got {len(logprobs)}")
    m = max(logprobs)
    exps = [math.exp(x - m) for x in logprobs]
    z = sum(exps)
    return {c: e / z for c, e in zip(CATEGORIES, exps, strict=True)}


# ---- MLX scoring ----------------------------------------------------------------------------


class Scorer(Protocol):
    def logprobs(self, user: str) -> list[float]: ...


class MlxScorer:
    """Summed completion log-probs of the 14 ids given (system, user); shared-prefix KV cache."""

    def __init__(self, model: Any, tokenizer: Any, system: str) -> None:
        self.model = model
        self.tok = tokenizer
        self.system = system
        self._prefix_cache: list[Any] | None = None
        self._n_prefix = 0
        self._prefix_ids: list[int] = []
        self._build_completions()

    # tokenization
    def _enc(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def _build_completions(self) -> None:
        import mlx.core as mx

        end = self._enc("<|im_end|>")
        comps = [self._enc(c.value) + end for c in CATEGORIES]
        if len({tuple(c) for c in comps}) != len(comps):
            raise ValueError("category ids are not distinct after tokenization")
        width = max(len(c) for c in comps)
        pad = end[-1]
        self._comp_len = [len(c) for c in comps]
        padded = [c + [pad] * (width - len(c)) for c in comps]
        self._comp = mx.array(padded)  # [14, T]
        # position j of the shifted logits predicts comp[:, j + 1]; only real tokens count
        self._comp_mask = mx.array(
            [[1.0 if j + 1 < n else 0.0 for j in range(width - 1)] for n in self._comp_len]
        )

    def _split_prompt(self, user: str) -> tuple[str, str]:
        text: str = self.tok.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": user}],
            add_generation_prompt=True,
            tokenize=False,
        )
        cut = text.index("<|im_start|>user")
        return text[:cut], text[cut:]

    def reset(self) -> None:
        """Drop the prefix cache (call after the weights change)."""
        self._prefix_cache = None

    def _ensure_prefix(self, prefix_text: str) -> None:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        if self._prefix_cache is not None:
            return
        ids = self._enc(prefix_text)
        cache = make_prompt_cache(self.model)
        self.model(mx.array(ids)[None], cache=cache)
        mx.eval([c.state for c in cache])
        self._prefix_cache, self._n_prefix, self._prefix_ids = cache, len(ids), ids

    def logprobs(self, user: str) -> list[float]:
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache, trim_prompt_cache

        prefix_text, rest_text = self._split_prompt(user)
        self._ensure_prefix(prefix_text)
        assert self._prefix_cache is not None
        cache = self._prefix_cache
        rest = self._enc(rest_text)
        logits = self.model(mx.array(rest)[None], cache=cache)
        lp0 = logits[0, -1].astype(mx.float32)
        lp0 = lp0 - mx.logsumexp(lp0)
        n = len(CATEGORIES)
        tiled: list[Any] = []
        for c in cache:
            k = KVCache()
            keys, values = c.state
            k.keys = mx.repeat(keys, n, axis=0)
            k.values = mx.repeat(values, n, axis=0)
            k.offset = int(c.offset)
            tiled.append(k)
        out = self.model(self._comp[:, :-1], cache=tiled).astype(mx.float32)  # [14, T-1, V]
        lp = out - mx.logsumexp(out, axis=-1, keepdims=True)
        tgt = self._comp[:, 1:]
        tok_lp = mx.take_along_axis(lp, tgt[..., None], axis=-1)[..., 0]
        total = (tok_lp * self._comp_mask).sum(axis=-1) + lp0[self._comp[:, 0]]
        mx.eval(total)
        trim_prompt_cache(cache, len(rest))
        return [float(x) for x in total.tolist()]


def _load_model(adapter_path: Path | None = None) -> tuple[Any, Any]:
    from mlx_lm import load

    repo = os.environ.get("NEWSREL_QWEN_MODEL", MODEL_REPO)
    if adapter_path is None:
        return load(repo)
    return load(repo, adapter_path=str(adapter_path))


def _model_revision() -> str:
    repo = os.environ.get("NEWSREL_QWEN_MODEL", MODEL_REPO)
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo, local_files_only=True)).name
    except Exception:  # provenance only
        return "unknown"


def _make_scorer(alias: str, paths: Paths, seed: int | None, prompter: Prompter) -> Scorer:
    """Load the model (+ adapter for LoRA) and wrap it. Patched in unit tests."""
    adapter = paths.artifacts(alias, seed) if alias == LORA else None
    model, tok = _load_model(adapter)
    return MlxScorer(model, tok, prompter.system)


def _prompter(alias: str, watchlist: list[Company]) -> Prompter:
    return ZeroShotPrompter(watchlist) if alias == ZEROSHOT else CompactPrompter(watchlist)


def score_pairs(
    scorer: Scorer, prompter: Prompter, pairs: list[CandidatePair]
) -> list[dict[Category, float]]:
    return [softmax_probs(scorer.logprobs(prompter.user(p))) for p in pairs]


def _val_threshold(
    probs: list[dict[Category, float]],
    val: list[CandidatePair],
    labels: dict[str, Category],
    weights: dict[str, float],
) -> tuple[float, float]:
    y = [is_relevant(labels[p.pair_id]) for p in val]
    w = [weights[p.pair_id] for p in val]
    return best_threshold(y, [p_relevant(pr) for pr in probs], w)


def _write_meta(path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8")


# ---- training -------------------------------------------------------------------------------


def train(
    student: str = LORA,
    seeds: list[int] | None = None,
    sweep: bool = False,
    limit: int | None = None,
    epochs: int | None = None,
    *,
    root: Path | None = None,
    iters: int | None = None,
    eval_every: int = LORA_EVAL_EVERY,
    val_limit: int | None = None,
) -> dict[str, Any]:
    """`qwen-zeroshot`: choose the threshold on `val` (no weights). `qwen-lora`: LoRA fine-tune per
    seed, eval on `val` every `eval_every` iterations, keep the best checkpoint by weighted F1.
    `limit` caps train rows (LoRA) or val rows (zero-shot); `iters` overrides the iteration count;
    `sweep` is accepted for CLI uniformity (no lr sweep for Qwen)."""
    del sweep
    paths = Paths(root or resolve_root())
    watchlist = load_watchlist()
    pairs, split, weights, labels = load_training(paths)
    va = [p for p in pairs if split[p.pair_id] == "val"]
    if val_limit is not None:
        va = va[:val_limit]
    if student == ZEROSHOT:
        if limit is not None:
            va = va[:limit]
        return _train_zeroshot(paths, watchlist, va, labels, weights)
    if student != LORA:
        raise ValueError(f"unknown student {student!r}")
    tr = [p for p in pairs if split[p.pair_id] == "train"]
    if limit is not None:
        tr = tr[:limit]
    if not tr or not va:
        raise ValueError(f"need train and val rows, got {len(tr)} / {len(va)}")
    out: dict[str, Any] = {}
    for seed in seeds or [0]:
        out[str(seed)] = _train_lora(
            paths,
            watchlist,
            tr,
            va,
            labels,
            weights,
            seed,
            epochs or LORA_EPOCHS,
            iters,
            eval_every,
        )
    if limit is None and iters is None:
        _update_manifest(paths)
    return out


def _update_manifest(paths: Paths) -> int | None:
    """Headline seed = best val weighted F1 among the trained LoRA seeds (val only), the same rule
    as the BERT backend; written to `evals/students/manifest.json`."""
    best: tuple[float, int] | None = None
    for seed in _trained_seeds(paths):
        meta = json.loads((paths.artifacts(LORA, seed) / "meta.json").read_text(encoding="utf-8"))
        f1 = float(meta["val_weighted_f1"])
        if best is None or f1 > best[0]:
            best = (f1, seed)
    if best is None:
        return None
    mpath = paths.students / "manifest.json"
    manifest: dict[str, Any] = {}
    if mpath.is_file():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    seeds = {str(k): int(v) for k, v in manifest.get("headline_seeds", {}).items()}
    seeds[LORA] = best[1]
    manifest["headline_seeds"] = dict(sorted(seeds.items()))
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{LORA}: headline seed {best[1]} (val weighted F1 {best[0]:.4f}) -> {mpath}", flush=True)
    return best[1]


def _train_zeroshot(
    paths: Paths,
    watchlist: list[Company],
    va: list[CandidatePair],
    labels: dict[str, Category],
    weights: dict[str, float],
) -> dict[str, Any]:
    if not va:
        raise ValueError("need val rows")
    prompter = _prompter(ZEROSHOT, watchlist)
    scorer = _make_scorer(ZEROSHOT, paths, None, prompter)
    t0 = time.perf_counter()
    probs = score_pairs(scorer, prompter, va)
    t, f1 = _val_threshold(probs, va, labels, weights)
    meta: dict[str, Any] = {
        "alias": ZEROSHOT,
        "seed": 0,
        "model": os.environ.get("NEWSREL_QWEN_MODEL", MODEL_REPO),
        "model_revision": _model_revision(),
        "threshold": t,
        "val_weighted_f1": f1,
        "train_n": 0,
        "val_n": len(va),
        "val_s_per_pair": (time.perf_counter() - t0) / len(va),
        "data_sha": _sha(paths.distill / "pairs.jsonl", paths.distill / "teacher" / "labels_T.csv"),
        "weights_sha": _sha_text(
            os.environ.get("NEWSREL_QWEN_MODEL", MODEL_REPO), _model_revision(), prompter.system
        ),
    }
    _write_meta(paths.artifacts(ZEROSHOT) / "meta.json", meta)
    print(f"{ZEROSHOT}: threshold={t:.4f} val weighted F1={f1:.4f} val_n={len(va)}")
    return meta


def _tokenize_example(
    tok: Any, system: str, user: str, category: Category
) -> tuple[list[int], int]:
    """(token ids, prompt length). Prompt = chat template through the assistant header; target =
    category id + end-of-turn. Over-long prompts lose middle tokens, never the header or target."""
    text: str = tok.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        add_generation_prompt=True,
        tokenize=False,
    )
    prompt = list(tok.encode(text, add_special_tokens=False))
    target = list(tok.encode(category.value, add_special_tokens=False)) + list(
        tok.encode("<|im_end|>", add_special_tokens=False)
    )
    room = MAX_TOKENS - len(target)
    if len(prompt) > room:
        keep_tail = 8
        prompt = prompt[: room - keep_tail] + prompt[-keep_tail:]
    return prompt + target, len(prompt)


def _batch(examples: list[tuple[list[int], int]]) -> tuple[Any, Any, Any]:
    import mlx.core as mx
    import numpy as np

    width = max(len(t) for t, _ in examples)
    toks = np.zeros((len(examples), width), dtype=np.int32)
    for i, (t, _) in enumerate(examples):
        toks[i, : len(t)] = t
    plen = np.array([p for _, p in examples], dtype=np.int32)
    total = np.array([len(t) for t, _ in examples], dtype=np.int32)
    return mx.array(toks), mx.array(plen), mx.array(total)


def _train_lora(
    paths: Paths,
    watchlist: list[Company],
    tr: list[CandidatePair],
    va: list[CandidatePair],
    labels: dict[str, Category],
    weights: dict[str, float],
    seed: int,
    epochs: int,
    iters_override: int | None,
    eval_every: int,
) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    prompter = CompactPrompter(watchlist)
    model, tok = _load_model()
    model.freeze()
    n_layers = len(model.layers)
    linear_to_lora_layers(model, n_layers, dict(LORA_CFG))
    scorer = MlxScorer(model, tok, prompter.system)
    examples = [
        _tokenize_example(tok, prompter.system, prompter.user(p), labels[p.pair_id]) for p in tr
    ]
    steps_per_epoch = math.ceil(len(examples) / LORA_BATCH)
    iters = iters_override or epochs * steps_per_epoch

    def loss_fn(m: Any, toks: Any, plen: Any, total: Any) -> Any:
        logits = m(toks[:, :-1])
        targets = toks[:, 1:]
        pos = mx.arange(1, targets.shape[1] + 1)[None, :]
        mask = mx.logical_and(pos >= plen[:, None], pos <= (total[:, None] - 1))
        ce = nn.losses.cross_entropy(logits.astype(mx.float32), targets) * mask
        return ce.sum() / mask.sum()

    opt = optim.Adam(learning_rate=LORA_LR)
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    out_dir = paths.artifacts(LORA, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_file = out_dir / "adapters.safetensors"
    _write_meta(
        out_dir / "adapter_config.json",
        {
            "fine_tune_type": "lora",
            "num_layers": n_layers,
            "lora_parameters": LORA_CFG,
            "model": os.environ.get("NEWSREL_QWEN_MODEL", MODEL_REPO),
        },
    )

    def evaluate() -> tuple[float, float]:
        model.eval()
        scorer.reset()
        probs = score_pairs(scorer, prompter, va)
        scorer.reset()
        model.train()
        return _val_threshold(probs, va, labels, weights)

    best: tuple[float, float, int] | None = None  # (f1, threshold, iteration)
    history: list[dict[str, float]] = []
    model.train()
    order: list[int] = []
    t0 = time.perf_counter()
    run_loss, run_n = 0.0, 0
    for it in range(1, iters + 1):
        if len(order) < LORA_BATCH:
            order = list(rng.permutation(len(examples))) + order
        take, order = order[:LORA_BATCH], order[LORA_BATCH:]
        # Gradient accumulation over micro-batches: one full batch of 8 x 512 tokens x 151k-vocab
        # logits is a single multi-GB Metal command buffer that macOS's GPU watchdog kills
        # ("Impacting Interactivity"). Same effective batch, smaller command buffers.
        acc: Any = None
        step_loss = 0.0
        n_micro = 0
        for j in range(0, len(take), LORA_MICRO_BATCH):
            toks, plen, total = _batch([examples[i] for i in take[j : j + LORA_MICRO_BATCH]])
            loss, grads = loss_and_grad(model, toks, plen, total)
            acc = grads if acc is None else tree_map(lambda a, b: a + b, acc, grads)
            mx.eval(acc, loss)
            step_loss += float(loss.item())
            n_micro += 1
        acc = tree_map(lambda g, k=n_micro: g / k, acc)
        opt.update(model, acc)
        mx.eval(model.parameters(), opt.state)
        run_loss += step_loss / n_micro
        run_n += 1
        if it % 10 == 0 or it == iters:
            el = time.perf_counter() - t0
            print(
                f"{LORA} s{seed} it {it}/{iters} loss {run_loss / run_n:.4f} {it / el:.2f} it/s",
                flush=True,
            )
            run_loss, run_n = 0.0, 0
        if it % eval_every == 0 or it == iters:
            t, f1 = evaluate()
            history.append({"iter": it, "val_weighted_f1": f1, "threshold": t})
            print(f"{LORA} s{seed} it {it}: val weighted F1 {f1:.4f} threshold {t:.4f}", flush=True)
            if best is None or f1 > best[0]:
                best = (f1, t, it)
                mx.save_safetensors(
                    str(adapter_file),
                    dict(tree_flatten(model.trainable_parameters())),
                )
    assert best is not None
    train_s = time.perf_counter() - t0
    meta: dict[str, Any] = {
        "alias": LORA,
        "seed": seed,
        "threshold": best[1],
        "val_weighted_f1": best[0],
        "best_iter": best[2],
        "iters": iters,
        "epochs": epochs,
        "batch_size": LORA_BATCH,
        "lr": LORA_LR,
        "lora": LORA_CFG,
        "train_n": len(tr),
        "val_n": len(va),
        "train_seconds": train_s,
        "it_per_s": iters / train_s,
        "history": history,
        "model_revision": _model_revision(),
        "data_sha": _sha(paths.distill / "pairs.jsonl", paths.distill / "teacher" / "labels_T.csv"),
        "weights_sha": _sha(adapter_file),
    }
    _write_meta(out_dir / "meta.json", meta)
    print(
        f"{LORA} s{seed}: best it {best[2]} val weighted F1 {best[0]:.4f} "
        f"threshold {best[1]:.4f} ({train_s:.0f}s)"
    )
    return meta


# ---- prediction -----------------------------------------------------------------------------


def _trained_seeds(paths: Paths) -> list[int]:
    base = paths.artifacts(LORA)
    return sorted(int(p.name[1:]) for p in base.glob("s*") if (p / "meta.json").is_file())


def predict(
    student: str = ZEROSHOT,
    set_name: str = "golden",
    *,
    root: Path | None = None,
    seed: int | None = None,
) -> list[Path]:
    """Score a pair set. `golden` writes `evals/students/qwen-zeroshot.jsonl` or one
    `qwen-lora.s<seed>.jsonl` per trained seed (latency at batch size 1, prefix cache warm);
    `val` writes under `artifacts/`."""
    paths = Paths(root or resolve_root())
    watchlist = load_watchlist()
    pairs = sorted(_load_set(paths, set_name), key=lambda p: p.pair_id)
    prompter = _prompter(student, watchlist)
    if student == ZEROSHOT:
        seeds: list[int | None] = [None]
    elif student == LORA:
        seeds = [seed] if seed is not None else list(_trained_seeds(paths))
        if not seeds:
            raise FileNotFoundError(f"no trained {LORA} adapters under {paths.artifacts(LORA)}")
    else:
        raise ValueError(f"unknown student {student!r}")
    written: list[Path] = []
    for s in seeds:
        meta_path = paths.artifacts(student, s) / "meta.json"
        meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        scorer = _make_scorer(student, paths, s, prompter)
        scorer.logprobs(prompter.user(pairs[0]))  # warm-up: builds the prefix cache, compiles
        rows: list[StudentPrediction] = []
        for p in pairs:
            t0 = time.perf_counter()
            probs = softmax_probs(scorer.logprobs(prompter.user(p)))
            cat, p_rel = emit_category(probs, meta["threshold"])
            ms = (time.perf_counter() - t0) * 1000.0
            rows.append(
                StudentPrediction(
                    pair_id=p.pair_id,
                    model=student,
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
        if set_name == "golden":
            name = student if s is None else f"{student}.s{s}"
            out = paths.students / f"{name}.jsonl"
        else:
            out = paths.artifacts(student, s) / f"{set_name}_predictions.jsonl"
        write_predictions(out, rows)
        print(f"{student}{'' if s is None else f' s{s}'}: wrote {len(rows)} predictions -> {out}")
        written.append(out)
    return written
