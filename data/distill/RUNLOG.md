# Distillation run log

Records what was run, not what was intended. Never write account ids, profile names or emails here.
Teacher protocol: docs/distill-plan.md.

Run dates: 2026-12-17 (data build, teacher labeling) and 2026-12-18 (training, prediction, bench, learning
curve). Hardware: Apple M2 Max, 64 GB; torch 2.16.0 (MPS), mlx 0.32.5, mlx-lm 0.29.1, transformers 4.57.6,
scikit-learn 1.10.0 (`evals/students/bench.json`).

## Setup

| field | value |
|---|---|
| sample command | `newsrel distill sample --n 4080 --seed 23` (run through `make distill-data`) |
| window | 2026-05-28 to 2026-11-26 (exclusive), 26 weekly windows |
| pool | 19,753 articles: HN 13,049, TechCrunch 3,011, Electrek 1,908, Ars Technica 1,785; EE Times not walked |
| pool pairs after dedup and leakage filter | 16,916 (126 duplicate articles and 10 leaking pairs dropped; leakage rules hit: article id 8, exact title 2) |
| sampled pairs | 4,080 (tiers: strict 2,415, loose 645, none 1,020); split: train 3,368, val 712 |
| pool manifest (`data/distill/pool/pool_manifest.json`) sha256 | `9d551d11bc254ad03c608f6c6787d9e4bdd9f9c7d43fcae61cef7159fc03e3c8` |
| sampled pairs (`data/distill/pairs.jsonl`) sha256 | `48405b32454c5a4f533acf0b30b6ca1deb3ad121fe408c4e5813ce3a75383cdc` |
| batch seeds | pass T 303, pass K 404, pass G 505 |
| rubric (`prompts/rubric.md`) sha256 | `2f9b175dc6a864bd218c0c5b7850667a514bd60ec321c8b50ffe518decec3d67` |
| instructions (`data/distill/TEACHER_INSTRUCTIONS.md`) sha256 | `ffb282e8c5cfbef0c5034f752dfd855536f98469ab1c17ff5e4525de11009d4b` |
| golden-labeler instructions (`labeling/LABELER_INSTRUCTIONS.md`) sha256 | `bb7856524610c88748fc927d55ee6313be52f056a63012aa4fd829c3bd411da6` |

## Teacher sessions

Teacher: Claude Opus (`opus` alias) through Claude Code agent sessions (no API key). One fresh session per
batch, given exactly `data/distill/TEACHER_INSTRUCTIONS.md` with `{INPUT_CSV}` / `{OUTPUT_CSV}` filled in.
K and G sessions never saw T labels or golden labels. 41 batches of 120 rows (34 T, 4 K, 3 G), 4,920 labeled rows,
all validated with `newsrel labels validate`. Dates: 2026-12-17 to 2026-12-18 (per-batch times were not recorded).

| pass | batch | input | output | model | rows | `labels validate` |
|---|---|---|---|---|---|---|
| T | 1 | `data/distill/teacher/batches/T_1.csv` | `data/distill/teacher/batches/T_1.labels.csv` | Claude Opus | 120 | pass |
| T | 2 | `data/distill/teacher/batches/T_2.csv` | `data/distill/teacher/batches/T_2.labels.csv` | Claude Opus | 120 | pass |
| T | 3 | `data/distill/teacher/batches/T_3.csv` | `data/distill/teacher/batches/T_3.labels.csv` | Claude Opus | 120 | pass |
| T | 4 | `data/distill/teacher/batches/T_4.csv` | `data/distill/teacher/batches/T_4.labels.csv` | Claude Opus | 120 | pass |
| T | 5 | `data/distill/teacher/batches/T_5.csv` | `data/distill/teacher/batches/T_5.labels.csv` | Claude Opus | 120 | pass |
| T | 6 | `data/distill/teacher/batches/T_6.csv` | `data/distill/teacher/batches/T_6.labels.csv` | Claude Opus | 120 | pass |
| T | 7 | `data/distill/teacher/batches/T_7.csv` | `data/distill/teacher/batches/T_7.labels.csv` | Claude Opus | 120 | pass |
| T | 8 | `data/distill/teacher/batches/T_8.csv` | `data/distill/teacher/batches/T_8.labels.csv` | Claude Opus | 120 | pass |
| T | 9 | `data/distill/teacher/batches/T_9.csv` | `data/distill/teacher/batches/T_9.labels.csv` | Claude Opus | 120 | pass |
| T | 10 | `data/distill/teacher/batches/T_10.csv` | `data/distill/teacher/batches/T_10.labels.csv` | Claude Opus | 120 | pass |
| T | 11 | `data/distill/teacher/batches/T_11.csv` | `data/distill/teacher/batches/T_11.labels.csv` | Claude Opus | 120 | pass |
| T | 12 | `data/distill/teacher/batches/T_12.csv` | `data/distill/teacher/batches/T_12.labels.csv` | Claude Opus | 120 | pass |
| T | 13 | `data/distill/teacher/batches/T_13.csv` | `data/distill/teacher/batches/T_13.labels.csv` | Claude Opus | 120 | pass |
| T | 14 | `data/distill/teacher/batches/T_14.csv` | `data/distill/teacher/batches/T_14.labels.csv` | Claude Opus | 120 | pass |
| T | 15 | `data/distill/teacher/batches/T_15.csv` | `data/distill/teacher/batches/T_15.labels.csv` | Claude Opus | 120 | pass |
| T | 16 | `data/distill/teacher/batches/T_16.csv` | `data/distill/teacher/batches/T_16.labels.csv` | Claude Opus | 120 | pass |
| T | 17 | `data/distill/teacher/batches/T_17.csv` | `data/distill/teacher/batches/T_17.labels.csv` | Claude Opus | 120 | pass |
| T | 18 | `data/distill/teacher/batches/T_18.csv` | `data/distill/teacher/batches/T_18.labels.csv` | Claude Opus | 120 | pass |
| T | 19 | `data/distill/teacher/batches/T_19.csv` | `data/distill/teacher/batches/T_19.labels.csv` | Claude Opus | 120 | pass |
| T | 20 | `data/distill/teacher/batches/T_20.csv` | `data/distill/teacher/batches/T_20.labels.csv` | Claude Opus | 120 | pass |
| T | 21 | `data/distill/teacher/batches/T_21.csv` | `data/distill/teacher/batches/T_21.labels.csv` | Claude Opus | 120 | pass |
| T | 22 | `data/distill/teacher/batches/T_22.csv` | `data/distill/teacher/batches/T_22.labels.csv` | Claude Opus | 120 | pass |
| T | 23 | `data/distill/teacher/batches/T_23.csv` | `data/distill/teacher/batches/T_23.labels.csv` | Claude Opus | 120 | pass |
| T | 24 | `data/distill/teacher/batches/T_24.csv` | `data/distill/teacher/batches/T_24.labels.csv` | Claude Opus | 120 | pass |
| T | 25 | `data/distill/teacher/batches/T_25.csv` | `data/distill/teacher/batches/T_25.labels.csv` | Claude Opus | 120 | pass |
| T | 26 | `data/distill/teacher/batches/T_26.csv` | `data/distill/teacher/batches/T_26.labels.csv` | Claude Opus | 120 | pass |
| T | 27 | `data/distill/teacher/batches/T_27.csv` | `data/distill/teacher/batches/T_27.labels.csv` | Claude Opus | 120 | pass |
| T | 28 | `data/distill/teacher/batches/T_28.csv` | `data/distill/teacher/batches/T_28.labels.csv` | Claude Opus | 120 | pass |
| T | 29 | `data/distill/teacher/batches/T_29.csv` | `data/distill/teacher/batches/T_29.labels.csv` | Claude Opus | 120 | pass |
| T | 30 | `data/distill/teacher/batches/T_30.csv` | `data/distill/teacher/batches/T_30.labels.csv` | Claude Opus | 120 | pass |
| T | 31 | `data/distill/teacher/batches/T_31.csv` | `data/distill/teacher/batches/T_31.labels.csv` | Claude Opus | 120 | pass |
| T | 32 | `data/distill/teacher/batches/T_32.csv` | `data/distill/teacher/batches/T_32.labels.csv` | Claude Opus | 120 | pass |
| T | 33 | `data/distill/teacher/batches/T_33.csv` | `data/distill/teacher/batches/T_33.labels.csv` | Claude Opus | 120 | pass |
| T | 34 | `data/distill/teacher/batches/T_34.csv` | `data/distill/teacher/batches/T_34.labels.csv` | Claude Opus | 120 | pass |
| K | 1 | `data/distill/teacher/batches/K_1.csv` | `data/distill/teacher/batches/K_1.labels.csv` | Claude Opus | 120 | pass |
| K | 2 | `data/distill/teacher/batches/K_2.csv` | `data/distill/teacher/batches/K_2.labels.csv` | Claude Opus | 120 | pass |
| K | 3 | `data/distill/teacher/batches/K_3.csv` | `data/distill/teacher/batches/K_3.labels.csv` | Claude Opus | 120 | pass |
| K | 4 | `data/distill/teacher/batches/K_4.csv` | `data/distill/teacher/batches/K_4.labels.csv` | Claude Opus | 120 | pass |
| G | 1 | `data/distill/teacher/batches/G_1.csv` | `data/distill/teacher/batches/G_1.labels.csv` | Claude Opus | 120 | pass |
| G | 2 | `data/distill/teacher/batches/G_2.csv` | `data/distill/teacher/batches/G_2.labels.csv` | Claude Opus | 120 | pass |
| G | 3 | `data/distill/teacher/batches/G_3.csv` | `data/distill/teacher/batches/G_3.labels.csv` | Claude Opus | 120 | pass |

Checks before moving on:

- [x] Every session saw only its batch, the rubric and the instructions.
- [x] K and G sessions had no access to T labels or `data/golden/golden.jsonl`.
- [x] `newsrel distill teacher-merge` ran; `data/distill/teacher/agreement.json` written.

Merged outputs (sha256): `data/distill/teacher/labels_T.csv` `e339a77acdef4fa0d7bc70d591f28407a5ced281024be22fc050d604639f7fdc`,
`labels_K.csv` `8358a2c356a7def002d3aa0fe513833fcb29c7eb8c9745ef8a9b6ceb764bce10`,
`labels_G.csv` `c57905ded8770523db65b9f6c786c16875002bc85a02b26d910043aa7ac4d2a7`.

## Agreement

| metric | value |
|---|---|
| T labels merged | 4,080 |
| K vs T: n | 480 |
| K vs T: binary raw agreement (Wilson 95%) | 97.3% [95.4%, 98.4%] (13 binary disagreements) |
| K vs T: category raw agreement | 89.4% |
| K vs T: binary kappa | 0.936 |
| K vs T: category kappa | 0.877 |
| G vs golden: binary F1 / P / R | 0.937 / 0.970 / 0.907 (n=360, 107 relevant) |
| G vs golden: binary kappa, category kappa | 0.912, 0.719 |
| G vs golden: raw binary / category agreement | 96.4% / 77.5% |
| G vs 60 author-labeled rows: binary F1 | 0.710 (P 0.786, R 0.647) |

## Training runs

Run on 2026-12-18 (local time), one job at a time, by a local script equivalent to `make distill-train distill-predict distill-bench distill-curve` (the `--sweep` flag is now in the Makefile). Step timings from
`artifacts/distill/logs/run_all.log`:

| step | start | end | wall-clock |
|---|---|---|---|
| train tfidf-lr (3 seeds) | 00:05:09 | 00:05:44 | 35 s |
| train qwen-zeroshot | 00:05:44 | 00:07:17 | 1 min 33 s |
| train mbert-base (lr sweep, 3 seeds) | 00:07:17 | 00:25:12 | 17 min 55 s |
| train qwen-lora (3 seeds) | 00:25:12 | 02:33:54 | 2 h 8 min 42 s |
| train mbert-large (lr sweep, 3 seeds) | 02:33:54 | 03:06:10 | 32 min 16 s |
| predict (golden, all students) | 03:06:10 | 03:09:21 | 3 min 11 s |
| bench | 03:09:21 | 03:12:35 | 3 min 14 s |
| learning curve | 03:12:35 | 03:36:12 | 23 min 37 s |
| total | 00:05:09 | 03:36:12 | 3 h 31 min |

Everything below was selected on the validation split (712 pairs, importance-weighted F1); golden was never
read for selection. Train set: 3,368 labels.

| student | chosen hyperparameters | headline seed | best epoch / iter | threshold | val weighted F1 | train time per run |
|---|---|---|---|---|---|---|
| tfidf-lr | C = 8 (grid 0.5, 2, 8) | 0 (deterministic) | n/a | 0.304 | 0.795 | under 1 min |
| mbert-base | lr 5e-5 (val F1 at 3e-5 / 5e-5 / 8e-5: 0.811 / 0.843 / 0.842); batch 32, 4 epochs | 0 | epoch 3 | 0.182 | 0.843 | 208 s |
| mbert-large | lr 3e-5 (val F1 at 1e-5 / 2e-5 / 3e-5: 0.825 / 0.856 / 0.876); batch 16 x 2 accumulation, 3 epochs | 0 | epoch 3 | 0.171 | 0.876 | 375 s |
| qwen-zeroshot | no training; threshold only | n/a | n/a | 0.798 | 0.499 | n/a (inference 0.118 s per val pair) |
| qwen-lora | lr 1e-4, rank 16, batch 8 (micro-batches of 2), 2 epochs, 842 iterations | 1 | iteration 842 | 0.692 | 0.886 | 2,680 s (seeds 0 and 2: 2,463 s and 2,562 s) |

Per-seed validation F1 and thresholds for the other seeds are in `artifacts/distill/*/s<seed>/meta.json` (not
committed). The headline seed per student is in `evals/students/manifest.json`. The mbert-large best lr sits at the
top edge of its grid, so a higher lr was not tried.

## Bench (`evals/students/bench.json`, golden pairs, 20 warm-up items)

| student | batch-1 p50 | batch-1 p95 | s per 1K pairs | peak memory |
|---|---|---|---|---|
| tfidf-lr | 0.57 ms | 0.89 ms | 0.21 | n/a |
| mbert-base | 9.0 ms | 11.9 ms | 4.51 | MPS 2,065 MB driver |
| mbert-large | 15.0 ms | 23.3 ms | 11.48 | MPS 3,097 MB driver |
| qwen-lora (headline seed 1, re-benched after the manifest fix) | 92.3 ms | 120.6 ms | 98.22 | MLX peak 3,473 MB |
| qwen-zeroshot | 113.5 ms | 148.8 ms | 139.36 | MLX peak 4,389 MB |

Student latency is local inference and excludes the network. The report's p50/p95 for students come from the
committed prediction files and differ slightly from this bench run. Golden-set results: `reports/eval_report.md`.

## Deviations / incidents

- Qwen LoRA training with a full batch of 8 sequences was killed by the macOS Metal GPU watchdog (one multi-GB
  command buffer). Fixed by gradient accumulation over micro-batches of 2 (same effective batch); the run above used it.
- EE Times was not walked (low yield), so its 2 golden rows are counted as an unseen feed.
- Per-batch session timestamps and the Claude Code version for the teacher sessions were not recorded.
