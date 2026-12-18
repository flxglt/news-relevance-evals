# Design note: distilling the relevance judge into local students

Train small local models on Claude teacher labels and measure how close they get to Sonnet 4.6 and
Haiku 4.5 on the same golden set, with no API cost per pair. Everything after the one-time teacher
labeling runs on one laptop (Apple M2 Max, 64 GB, PyTorch MPS and MLX). No Bedrock, no paid API.

Scope: a disjoint training set built from free historical metadata; Claude Opus teacher labels under
the existing rubric; four student families; evaluation through the existing offline harness, so
`make eval` reports students next to Haiku and Sonnet. Out of scope: serving the students in the
AWS pipeline, article bodies, changing the rubric or the gates.

## Questions this answers

1. How much of Sonnet's model-only F1 (0.822) does a 150M to 1.5B-parameter local model recover from
   about 4K teacher labels?
2. Which student wins per unit of training effort: TF-IDF, an encoder fine-tune, or a LoRA'd small LLM?
3. How many teacher labels are enough (learning curve)?
4. What does it cost and how fast is it, measured, not projected?

**Primary comparison, fixed before any student sees the golden set:** paired bootstrap ΔF1 of the
headline student (ModernBERT-large) minus Sonnet 4.6, model-only, all 360 golden pairs. "Matches
Sonnet" is claimed only if that 95% interval contains 0; "beats Haiku" only if the ΔF1 vs Haiku
interval is entirely above 0. Every other comparison is secondary and reported without
multiple-comparison correction.

## Training data

### Sources (probed 2026-12-17)

The 9 RSS feeds in `config/sources.yaml` serve only recent items, so history comes from two
free, keyless sources, under the same data rules as the snapshot: title, URL, domain, date and a
publisher description of at most 300 characters. No article page is ever fetched.

| Source | Probe | Use |
|---|---|---|
| HN Algolia `search`, per-company query, `created_at_i` filtered | 2026-01-01 to 2026-11-26 raw `nbHits`: Microsoft 3,163, Intel 4,480, Nvidia 2,155, Amazon 1,630, Cloudflare 1,625, Tesla 788, Oracle 428, TSMC 279, Snowflake 173, Arm Holdings 117, ASML 89, Rivian 52, Lucid Motors 2. AMD 76,741, AWS 38,233, BYD 18,587 and Micron 5,312 are inflated by matches on URL and author fields. One month (October 2026) through the repo's own `parse_hits`, `dedup_articles` and `build_pairs`: 4,531 hits, 3,578 articles, 4,216 candidate pairs, 974 with a loose mention, 830 passing the v2 entity match | Bulk of the pool, headline only |
| WordPress paged feeds (`/feed/?paged=N`) | TechCrunch page 170 reaches 2026-05-23 (20 items/page), Ars Technica page 110 reaches 2026-05-06 (20/page), Electrek page 40 reaches 2025-05 (150/page), EE Times 10/page. Every item has a description. Watchlist pairs per item: Electrek 0.41 to 0.43, TechCrunch 0.20 to 0.25, Ars 0.15, EE Times 0.10 | RSS share of the pool, with descriptions |
| The Verge, CNBC, Tom's Hardware, DCD, InsideEVs | Latest-N only, no paging | Not in training. With EE Times (not walked), 48 of the 103 golden RSS rows come from feeds absent from training, reported as an unseen-feed slice |
| GDELT | 429 on 5 of 6 requests (earlier probe) | Not used |

### Window and pool

- **Window:** 26 weekly windows from 2026-05-28 to 2026-11-26 (exclusive). The earliest golden
  item is dated 2026-12-03, so there is a gap of at least one week between training and eval.
- **HN:** the snapshot's own ingest, per company and per week, `hitsPerPage=100`, exactly as the
  snapshot was built, so the HN noise (URL and author matches) has the same shape as in the golden
  set. 26 weeks × 17 terms = 442 requests at 30/min.
- **RSS:** Electrek, TechCrunch and Ars Technica pages walked back to the window start, about
  270 requests at 1 per 2 s, stopping at the first page older than the window. EE Times was left out
  (low yield: about 120 pages for about 100 pairs), so it counts as an unseen feed.
- **Expected pool:** about 18K HN pairs (the snapshot week had 693 HN pairs; about 6.7K of the 26-week
  total carry a mention) plus 1.6K to 1.9K RSS pairs (Electrek about 800, TechCrunch about 600, Ars
  about 270). Data is not the constraint; teacher labels are.
- **Built:** 19,753 articles (HN 13,049, TechCrunch 3,011, Electrek 1,908, Ars Technica 1,785), 16,916 pairs after dedup and the
  leakage filter.
- The pool is built pre-gate (the same `build_pairs` as the snapshot), so the training distribution
  covers what the model sees model-only (all 360) and end-to-end (gate survivors).

### Sampling

Golden pairs fall into three tiers computed from features alone (no labels):

| Tier | Definition | Golden pairs | Relevant |
|---|---|---|---|
| `none` | no loose mention and no v2 entity match (HN query noise) | 136 | 0 (0%) |
| `loose` | loose mention, fails the v2 entity match | 50 | 4 (8%) |
| `strict` | passes the v2 entity match | 174 | 103 (59%) |

The `none` tier is cheap to learn and nearly free of positives, so the teacher budget goes where the
decisions are. Target **4,080 pairs** (34 batches of 120; the sample as built has 2,415 `strict`, 645 `loose` and 1,020 `none`
because some companies have fewer `strict` pairs than their quota):

| Tier | Share | Pairs | Expected relevant (golden tier rates) |
|---|---|---|---|
| `strict` | 60% | 2,448 | about 1,440 |
| `loose` | 15% | 612 | about 50 |
| `none` | 25% | 1,020 | about 0 |
| total | | 4,080 | about 1,490 (37%; golden 30%) |

- Within `strict` and `loose`, RSS pairs fill up to 40% of the tier (golden: 29% RSS overall).
- Company stratification: at most 300 `strict` pairs per company; companies with fewer available
  (Lucid, Rivian, ASML, Arm, Snowflake, TSMC, Oracle) contribute everything they have.
- Seeded (`--seed 23`), sorted by `pair_id`, so independent of fetch order.
- **Prior correction.** The sample over-represents `strict`. Each training pair carries an importance
  weight `w = pool_share(tier) / sample_share(tier)`, computed from the unlabeled training pool,
  never from the golden set. Weights are used only when choosing thresholds and checkpoints on the
  validation split, so those choices target the pool's natural mix rather than the enriched sample.

### Leakage control (disjoint from the 360 golden pairs)

A training pair is dropped if its article matches **any** golden article, for any company:

1. `article_id` equal (sha256 of the canonical URL);
2. canonical URL or raw URL equal;
3. near-duplicate title: equal `normalize_title`, or content-token Jaccard ≥ 0.7 (stop words removed,
   at least 4 tokens), or character 5-gram Jaccard ≥ 0.8.

Within the pool, the existing URL-then-title dedup applies first. `newsrel distill sample` writes
`data/distill/leakage_report.json` (pairs dropped per rule, plus every training title with a
similarity of 0.5 to 0.7 to a golden title, for eyeballing) and fails if any check still finds an
overlap after filtering. The leakage filter is the only distill code that reads `golden.jsonl`.

The golden set is never used to tune any student. The golden dev split was already used to tune gates
v2; students leave the gates unchanged, and the end-to-end headline stays on the test split.

### Validation split

**Temporal:** pairs from the last 4 weekly windows (2026-10-29 to 2026-11-26), about 15% of the sample,
form `val`; the earlier 22 weeks form `train`. The golden set lies in the future of the training data,
and a temporal holdout mimics that shift better than a random one. All thresholds, learning rates,
epoch choices and seed selection use `val` only.

## Teacher protocol

The teacher is Claude Opus (Claude Code `opus` alias), run exactly like the golden labelers: one fresh
agent session per 120-row batch, given only its batch CSV, `prompts/rubric.md` and the instructions.

- **Inputs:** batch CSVs with the existing columns (`row_no, pair_id, company_id, company_name,
  company_profile, title, domain, published_at, description, source`), written by the existing
  `write_label_batches`.
- **Instructions:** `data/distill/TEACHER_INSTRUCTIONS.md` is `labeling/LABELER_INSTRUCTIONS.md`
  verbatim plus one hard rule: do not read anything under `data/distill/` except the assigned batch,
  nor `evals/students/`. Both sha256s go in the run log.
- **Output schema:** unchanged (`pair_id, category, confidence, rationale`), checked with
  `uv run newsrel labels validate <out> --input <in>`. Same rubric, same closed 14-category set.

| Pass | Rows | Batches | Shuffle seed | Purpose |
|---|---|---|---|---|
| T | 4,080 training pairs | 34 | 303 | training labels |
| K | 480 pairs, stratified subset of T (12%) | 4 | 404 | teacher self-agreement (Cohen's κ, binary and category, Wilson CI on raw agreement) |
| G | the 360 golden pairs, blind | 3 | 505 | teacher ceiling |

41 agent sessions, 4,920 labeled rows. T is the training label for every pair; K only measures
consistency. Low-confidence rows are kept (an ablation that drops them is optional).

**Teacher ceiling.** Pass G is a third independent Opus pass over the golden pairs. Its F1 against the
golden labels is the best a perfect imitator of the teacher could score. It is not an accuracy figure:
golden labels are themselves the consensus of two Opus passes (295 of 360 unchanged by the author), so
G vs golden mostly measures Opus self-consistency. G is also scored on the 60 author-labeled rows,
the only labels in the repo not produced by Opus.

## Students

All students read the same fields: company name, ticker, sector and one-line profile, plus headline,
source domain and description. The publication date is left out of the encoder inputs: training dates
(May to November) and golden dates (December) never overlap, so a date feature could only learn a
spurious shift; the date gate handles recency.

**Target: the 14-way category, with relevance derived.** Category supervision is richer than a bit
(it separates `wrong_entity` from `passing_mention` from `consumer_content`), the student stays a
drop-in producer of the pipeline's `Judgment` contract, and per-category error analysis keeps working.
The relevance score is `p_rel = Σ p(c)` over the 7 relevant categories. To keep "category determines
relevance" true after thresholding, the emitted category is the argmax over relevant categories when
`p_rel ≥ t`, otherwise the argmax over not-relevant categories. A direct binary head is an optional
ablation on ModernBERT-base.

**Threshold `t`:** maximizes importance-weighted F1 on `val`, searched over the observed `p_rel`
values, and is written into the prediction file.

| Student | Setup | Selection on `val` | Seeds | Est. train time (M2 Max) |
|---|---|---|---|---|
| (a) `tfidf-lr` | Word 1-2 grams + char_wb 3-5 grams on headline + description, with the pair's company aliases (incl. executive aliases) replaced by `__CO__` and other watchlist companies by `__OTHER__`; plus booleans: loose mention, v2 entity match, alias in headline, headline starts with alias, has description, HN vs RSS. Multinomial logistic regression, `max_iter=2000` | C ∈ {0.5, 2, 8} | 1 (deterministic) | under 1 min |
| (b) `mbert-base` | `answerdotai/ModernBERT-base` (149M), sequence pair (company text, item text), max 256 tokens, dynamic padding, AdamW, weight decay 0.01, 10% warmup then linear decay, batch 32, 4 epochs, fp32, `attn_implementation="sdpa"`, `reference_compile=False` (no torch.compile on MPS) | lr ∈ {3e-5, 5e-5, 8e-5} on seed 0; best epoch by weighted val F1 | 0, 1, 2 | about 3.5 min per run (measured); about 18 min with the sweep and 3 seeds |
| (c) `mbert-large` | `answerdotai/ModernBERT-large` (395M), same recipe, batch 16 × 2 accumulation, 3 epochs | lr ∈ {1e-5, 2e-5, 3e-5} on seed 0; best epoch | 0, 1, 2 | about 6 min per run (measured); about 32 min with the sweep and 3 seeds |
| (d0) `qwen-1.5b-zeroshot` | `Qwen/Qwen2.5-1.5B-Instruct`, bf16, MLX, the scorer's own system prompt (`render_system`: rubric + watchlist) and `render_user`, no training | threshold only | n/a | 0; inference about 2 to 10 min for 360 pairs |
| (d1) `qwen-1.5b-lora` | mlx-lm LoRA layers on all 28 layers with a custom training loop, rank 16, scale 2.0, dropout 0.05, q/k/v/o projections; lr 1e-4, batch 8 (accumulated over micro-batches of 2), 2 epochs, loss on the completion only, max 512 tokens. Compact prompt (about 200 tokens: a 5-line task statement, the company profile, the item); target = the category id | best checkpoint by weighted val F1 (eval every 100 iters) | 0, 1, 2 | 41 to 45 min per seed (measured) |

Notes:

- **Qwen scoring by likelihood, not generation.** Both Qwen variants score the 14 category ids as
  completions (summed token log-probs, softmax over the 14, prompt KV cache reused). That yields
  `p_rel` for thresholding and rules out format failures; greedy decoding would add a parser and a
  failure mode that says nothing about relevance skill.
- **Why a compact prompt for LoRA.** The full rubric prompt is about 2.6K tokens; training on it would
  multiply training tokens by about 12 and take several hours per epoch. The adapter learns the
  decision boundary from labels. Zero-shot keeps the full rubric, because without training the rubric
  is all it has. LoRA on the full prompt is a possible follow-up, not part of this plan.
- **Optional (d2), rationale distillation:** target = teacher rationale, then category, scored on the
  category only. Teacher rationales come for free with the labels. Not run.
- **Reproducibility.** MPS kernels are not bit-deterministic, so a retrain reproduces within seed noise,
  not exactly. The committed prediction files are what the eval scores, the same way recordings are
  for Bedrock.
- **Learning curve:** nested, stratified subsets of `train` with 500, 1,000, 2,000 and all (3,368)
  labels; the same `val`; ModernBERT-base (3 seeds each, the lr chosen at full size) and TF-IDF.
  About 30 extra minutes.

Total laptop compute was about 3.5 hours (train, predict, bench and curve), unattended.

## Evaluation

Students go through the same `build_results` path as Haiku and Sonnet:

- **Model-only** on all 360 golden pairs, and per split part (dev, test), with 95% bootstrap CIs
  (2,000 resamples, seed 0).
- **End-to-end with gates v2** on the 180-pair test split; gate-dropped pairs count as predicted negative.
- **Paired bootstrap ΔF1** with the existing `paired_bootstrap_delta`, for every student against Sonnet
  4.6 and against Haiku 4.5, model-only (all 360) and end-to-end (test).
- **Seeds.** The report gives mean ± sd of F1 across the 3 seeds. The ΔF1 rows and the README use the
  seed with the best `val` F1, picked before scoring on the golden set, and recorded in
  `evals/students/manifest.json`.
- **Slices** (from the existing error analysis, plus one new slice): HN vs RSS, with vs without description,
  RSS from feeds seen in training (Electrek, TechCrunch, Ars) vs unseen feeds,
  per gold category, per company.
- **Label-source checks:** each student and each LLM scored on the 60 author-labeled rows (already in
  the report as `author_subset`), next to the teacher ceiling (pass G).

### Latency, throughput, cost

Measured with `newsrel distill bench` over the 360 golden pairs, after 20 warm-up items: p50 and p95 latency
at batch size 1, throughput (pairs/s) at batch size 32 (encoders) or with the shared-prefix KV cache (Qwen),
peak memory, and training wall-clock per run. Hardware and library versions are recorded in
`evals/students/bench.json`. Bedrock latencies (p50 1,026 ms Haiku, 1,368 ms Sonnet) include the network;
student latencies do not. The table says so.

Cost, stated in this order:

1. **Marginal API cost per pair: $0.** Local inference.
2. **Compute:** measured laptop wall-clock for training (one-time) and for inference (seconds per 1K pairs).
3. **Teacher labels:** 41 Claude Code agent sessions run under a subscription, no metered API charge. For
   scale, a labeled estimate: 4,920 rows scored by Sonnet 4.6 on Bedrock at the measured $3.91 per 1K pairs
   would cost about $19. Any Opus-equivalent figure is computed from the AWS Price List API on the day it is
   written, the same way `config/models.yaml` was priced, and labeled hypothetical.
4. **Context.** At this watchlist size a weekly run costs $1.21 with Sonnet (310 post-gate pairs), so the
   dollars saved are small. The case for a student is latency, offline operation, no per-call vendor
   dependency, and scale: cost grows linearly with watchlist size and feed volume for the API, and not
   for the student.

An optional hypothetical cloud figure (measured inference time × an on-demand GPU instance price, with the price
source and date) may be added. It is labeled hypothetical and kept out of the main table.

## Repo integration

### Layout

```text
src/newsrel/distill/
  __init__.py
  history.py      # HN weekly windows + WordPress paged feeds -> pool (network; rate-limited, retried)
  data.py         # tiers, seeded sampling, leakage filter, temporal split, importance weights (pure)
  teacher.py      # batch writing, merge, validate, agreement for passes T/K/G (pure; reuses evals.labels)
  features.py     # text formatting, company masking (pure)
  threshold.py    # weighted-F1 threshold, category-consistent emission (pure)
  predictions.py  # prediction file schema, IO, -> ModelRunInput (pure)
  bench.py        # latency/throughput harness (backend-agnostic)
  backends/       # heavy imports only here; excluded from pyright strict
    tfidf.py  bert.py  qwen_mlx.py
data/distill/
  TEACHER_INSTRUCTIONS.md  RUNLOG.md  pool_manifest.json  leakage_report.json
  pairs.jsonl  split.json  weights.json
  teacher/batches/{T,K,G}_k.csv(.labels.csv)  teacher/labels_{T,K,G}.csv  teacher/agreement.json
evals/students/
  <alias>[.s<seed>].jsonl  manifest.json  bench.json  curve/*.jsonl
```

Gitignored: `data/distill/pool/` (about 20K pairs, about 12 MB; rebuilt by `distill-data`; its counts and
sha256 are in `pool_manifest.json`) and `artifacts/distill/` (weights and adapters, sha256 in
`manifest.json`). Committed: the 4,080 sampled pairs, all teacher labels and the student predictions, so
anyone can retrain or re-score without the network.

### Prediction file (one line per golden pair)

```json
{"pair_id": "…", "model": "mbert-large", "seed": 1, "category": "product_business",
 "p_relevant": 0.81, "threshold": 0.42, "latency_ms": 11.3, "train_n": 3468,
 "data_sha": "…", "weights_sha": "…"}
```

`predictions.load_student(path)` turns it into `ScoreOutcome(status=OK, judgment=Judgment(category,
rationale="p_relevant=0.81 (student)"))` and a `ModelRunInput` with empty cost and the recorded latency.
Relevance stays derived from the category.

### Eval changes (`src/newsrel/evals/report.py`)

- `run_eval` also loads every `evals/students/*.jsonl` (headline seeds from `manifest.json`) and the
  teacher pass G, after the recorded LLMs. Pure JSON, no torch, so CI stays light and offline.
- `ModelResult.kind`: `api | local | labeler`. Cost renders as `$0 API` for `local`, and a new
  `local s/1K pairs` column takes the bench figure. `labeler` rows (pass G) are kept out of the deltas.
- `build_results(delta=...)` takes a list of pairs instead of one tuple; the default stays
  Sonnet − Haiku first, so the existing README sentence and numbers do not move.
- New `students` section in `results.json` and `eval_report.md`: seed mean ± sd, ΔF1 table, learning curve,
  unseen-feed slice, teacher κ and teacher ceiling.

### CLI and Make targets

| Make target | Command(s) | Network | Heavy deps |
|---|---|---|---|
| `distill-data` | `newsrel distill history --start 2026-05-28 --end 2026-11-26`, then `newsrel distill sample --n 4080 --seed 23` (leakage filter, split, weights, T/K/G batches) | yes (history only) | no |
| `distill-teacher-merge` | `newsrel distill teacher merge` (validate all batches, merge T/K/G, agreement) | no | no |
| `distill-train` | `newsrel distill train --student {tfidf-lr,mbert-base,mbert-large,qwen-lora} [--seeds 0,1,2] [--sweep]` | first run downloads approved weights | yes |
| `distill-predict` | `newsrel distill predict --set golden` (all students, writes `evals/students/`), `newsrel distill bench`, `newsrel distill curve` | no | yes |

`make eval` needs none of these: it reads the committed prediction files.

### Dependencies and CI

- `pyproject.toml` gains a non-default dependency group `distill`: torch, transformers (≥ 4.48, for
  ModernBERT), accelerate, safetensors, scikit-learn, and mlx and mlx-lm under the marker
  `sys_platform == 'darwin' and platform_machine == 'arm64'`. `uv sync --locked` installs only `dev`, so CI
  is unchanged; locally `uv sync --group distill`. `uv.lock` grows, installs do not.
- `[tool.pyright] exclude` gains `src/newsrel/distill/backends`, the only place that imports
  torch, transformers, sklearn or mlx; ruff still lints it. Everything else in `distill/` stays strict.
- No training, no weights and no downloads in CI.

### Tests (offline, pytest-socket on)

| Test | Proves |
|---|---|
| `test_distill_history.py` | paged-feed walker stops at the window start, requests only feed URLs (never an article URL), honours the limiter; HN week windows are contiguous and non-overlapping. Fixture XML, no network |
| `test_distill_data.py` | tier assignment; seeded sampling is order-independent and meets quotas; the leakage filter drops each of the three overlap kinds (crafted pairs) and the post-filter check finds none; the temporal split has no overlap; weights sum correctly |
| `test_distill_teacher.py` | batch files match `BATCH_COLUMNS`; merge rejects duplicates and missing rows; K agreement uses `evals.labels.agreement` |
| `test_distill_threshold.py` | weighted-F1 threshold on a toy set; the emitted category is always consistent with `p_rel ≥ t` |
| `test_distill_predictions.py` | file schema round-trip; a fake student file flows through `build_results` with `kind=local`; deltas list includes student vs Sonnet and Haiku; missing pair ids fail loudly |
| `test_report.py` (extended) | with no student files the Haiku/Sonnet results are byte-identical to today's |

## README and design doc

- README top table: add rows for the headline student (ModernBERT-large), the best cheaper student and
  the teacher ceiling, with columns F1 [CI] model-only, P, R, `$/1K pairs` (`$0 API`), local p50,
  end-to-end F1 on test. Add one bullet with the primary ΔF1 vs Sonnet and its interval.
- README "Distillation" section: student table with seed mean ± sd, learning curve (a Markdown table;
  optionally a Mermaid `xychart-beta`), cost framing as above, caveats.
- `docs/design.md`: a "Distillation" section (data, teacher, students, eval) and a revision-history entry.
- `DATA_NOTICE.md`: paged WordPress feeds and HN history under the same metadata-only rules.

## Hypotheses (written before training)

- TF-IDF + LR lands near Haiku on the `strict` tier and loses on `loose` (the subject test needs syntax).
- ModernBERT-base and -large land between Haiku (0.701) and Sonnet (0.822) model-only; large by a small,
  possibly non-significant margin over base.
- Qwen zero-shot is far below Haiku; LoRA closes most of the gap to ModernBERT at higher latency.
- The learning curve is still rising at full size for TF-IDF and flattening for the encoders after 2K labels.
- Students lose most on headline-only HN items and on the unseen RSS feeds.

## Risks and limitations

- **Same yardstick as the teacher.** Golden labels are an Opus consensus; the teacher is Opus. A student
  that copies Opus's quirks (security advisories ruled `product_business`, the product vs consumer line)
  is rewarded for it, while Sonnet and Haiku are not. A student "matching Sonnet" therefore means matching
  Sonnet *as judged by Opus*. Mitigations: teacher ceiling (pass G), teacher κ (pass K), and every model
  scored on the 60 author-labeled rows (n = 60, wide intervals). A clean test needs fresh, independently
  labeled data.
- **Batch context.** Teacher sessions see 120 rows at once; the Bedrock models see one pair. Cross-row
  consistency may help the teacher in ways no per-pair model gets.
- **Temporal and source shift.** Training is May to November, golden is December; 6 golden RSS feeds
  (48 rows) are absent from training. Reported as slices, not hidden.
- **Small eval n.** 107 relevant pairs (55 in test); student-vs-Sonnet intervals will be about 0.1 to 0.15
  wide. "No significant difference" is a likely, valid outcome.
- **HN dates are submission dates** (existing limitation). Some training items will be resubmitted older
  stories; the near-duplicate filter catches those that are also in the golden set.
- **Prior shift.** The enriched sample has about 37% relevant against 30% in the golden set; importance
  weights on `val` correct the threshold choice, not the training loss.
