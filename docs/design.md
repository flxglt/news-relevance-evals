# Design note: news-relevance-evals

Screen public tech/EV news for a 16-company watchlist: deterministic gates first, then Claude on Amazon
Bedrock for relevance, measured by an offline eval over a labeled golden set. Results live in
[`reports/eval_report.md`](../reports/eval_report.md); this note explains how the system is built and why.

Scope: ingest → dedup → gates → LLM scoring → fail-closed publish; golden set, metrics, cost, error
analysis; record/replay; Terraform (validated, never applied); CI. Out of scope: article bodies (never
fetched), semantic dedup, UI, Batch inference, deployment.

## Architecture

```mermaid
flowchart LR
  RSS[9 publisher RSS feeds] & HN[HN Algolia API] --> ING[Ingest + normalize]
  ING --> DD[Dedup: canonical URL + title] --> PAIR[Candidate pairs: article x company]
  PAIR --> G1{Source gate} -->|pass| G2{Date gate} -->|pass| G3{Entity gate}
  G1 & G2 & G3 -->|drop| DROP[(gated_out.jsonl)]
  G3 -->|pass| LLM[Bedrock Converse + tool schema]
  LLM -->|ok| PUB[(published.jsonl)]
  LLM -->|refusal / invalid / error| REV[(needs_review.jsonl)]
  PUB & REV --> FIN{Finalize, fail-closed} -->|heartbeat| CW[CloudWatch alarm]
```

The unit of judgment is an (article, company) **pair**. Every gate is evaluated for every pair (so drops
can be attributed); a pair passes only if no gate fails. AWS shape (Terraform only): EventBridge Scheduler →
Step Functions (Ingest → Gate → Map(Score chunks) → Finalize; Catch → MarkFailed) → Lambdas → S3 `runs/{run_id}/`.

## Data sources and licensing

| Source | Probe (2026-12-17) | Decision |
|---|---|---|
| 9 publisher RSS feeds (Ars Technica, TechCrunch, The Verge, CNBC Tech, Electrek, Tom's Hardware, DCD, EE Times, InsideEVs) | all 200, 10–150 items, each with a description | Primary: dated, publisher-written summaries made for syndication |
| HN Algolia `search`, per-company query, date-filtered | 200 | Secondary: free, keyless, headline-only, noisy (good for the gates) |
| GDELT DOC 2.0 | 1×200, 5×429 over 6 requests spaced 7–90 s | Rejected: not reproducible for someone cloning the repo |
| Google News RSS | not probed | Excluded by its terms of service |

Metadata only: URL, title, domain, date and the publisher's RSS description (HTML-stripped, ≤300 chars).
Article URLs are never fetched at any stage, and a unit test proves ingest never requests one. Copyright
stays with publishers; see [`DATA_NOTICE.md`](../DATA_NOTICE.md). The snapshot is one 7-day window committed
under `data/snapshot/2026-12-17/` (822 candidate pairs), so the eval is stable while feeds drift.

## Watchlist

16 companies across semiconductors (NVIDIA, AMD, Intel, TSMC, ASML, Arm, Micron), cloud (Microsoft, Amazon,
Oracle, Snowflake, Cloudflare) and EV (Tesla, Rivian, Lucid, BYD), in `config/watchlist.yaml`. The names
include ambiguity traps on purpose, so the entity gate has real work to do:

| Mechanism | Example |
|---|---|
| Case-insensitive aliases | `nvidia`, `taiwan semiconductor`, `amazon web services` |
| Case-sensitive aliases that need a context term | `Arm` needs one of chip, cpu, licens, softbank, …; `Oracle` needs cloud, database, ellison, … |
| Veto patterns | `robot(ic)? arm`, `nikola tesla`, `\d+\s?microns?`, `oracle of omaha`, `lucid dream`, `amazon (river\|rainforest)` |
| Profile line for the prompt | "Arm Holdings: UK chip-architecture licensor (CPU IP, royalties), majority-owned by SoftBank." |

Known gap: Title Case headlines defeat case-sensitive aliases ("Robot Arm Startup"); context terms and vetoes
mitigate it, and the gate backtest measures what slips through.

## Rubric

[`prompts/rubric.md`](../prompts/rubric.md) is the single source of truth, rendered verbatim into the scorer's
system prompt and given verbatim to the labeling agents. A pair is relevant only if the company is a principal
subject, the item reports a new company-specific development, and no exclusion applies. Binary relevance is
**derived** from a closed set of 14 categories, so a label and its verdict cannot contradict each other:

- Relevant: `financial_results`, `strategy_ma`, `leadership_org`, `product_business`, `partnership_customer`, `legal_regulatory`, `operations_supply`
- Not relevant: `passing_mention`, `market_commentary`, `consumer_content`, `wrong_entity`, `opinion_no_news`, `stale_rehash`, `other_not_relevant`

The model must call the `record_judgment` tool with `rationale` (one sentence) first, then `category`.
No call, or an invalid call, is a failure and is never guessed.

## Labeling protocol

1. `newsrel golden sample --n 360 --seed 7`: 360 pairs drawn **before gates** from the deduped snapshot
   (stratified by company, ≤30 per company, a floor of HN and RSS items per sector), so the gate backtest is
   unbiased. Six batch CSVs of 120 rows (pass A and pass B shuffled with seeds 101 and 202), metadata only.
2. Passes A and B: six fresh Claude Code agent sessions, one per batch, each given only its batch,
   `labeling/LABELER_INSTRUCTIONS.md` and the rubric. Labeler: Claude Opus (Claude Code `opus` model alias,
   Claude Code 2.1.300), 2026-12-17. Labeling finished before any golden pair was sent to Bedrock.
3. `newsrel labels agree`: Cohen's κ on binary relevance and on category, per company; A≠B disagreements to
   `labeling/disagreements.csv`.
4. The author adjudicates every A≠B binary disagreement (`labeling/adjudication.csv`).
5. Blind spot-check: `newsrel review export --n 60 --seed 11` (random, stratified by company, no agent or model
   labels shown). Blind labels are kept in `labeling/author_review_blind.csv`; any change made after unblinding
   goes to `labeling/author_review.csv` with an `author_note`. Agreement is reported on the blind labels.
6. `newsrel golden build`: precedence is author spot-check > adjudication > agent consensus. `label_source` is
   `judge` (A and B agreed), `author_confirmed` or `author_overridden`.

Outcome: binary κ 0.959 between passes (6 disagreements, 3 of them security advisories the rubric has no rule
for, all ruled `product_business`); blind author agreement 80.0%, κ 0.514; 5 author labels corrected after
unblinding. Full log with sha256s: [`labeling/RUNLOG.md`](../labeling/RUNLOG.md).

## Metrics

All offline and deterministic (seeded), from `data/golden/golden.jsonl` plus recordings.

| Metric | Definition |
|---|---|
| Precision / recall / F1 | Positive = relevant. Model-only on all 360 pairs; end-to-end = gates then model, gate-dropped pairs predicted negative |
| 95% CI | Percentile bootstrap over pairs, 2,000 resamples, seed 0 |
| ΔF1 (Sonnet − Haiku) | Paired bootstrap (same resample indices); "no significant difference" is a valid result |
| Dev/test split | Seeded 50/50, stratified by company and relevance (`data/golden/split.json`); gate changes tuned on dev, end-to-end headline on test |
| Agreement | Cohen's κ (binary, category), Wilson interval on raw agreement |
| Format failures | Calls with no valid `record_judgment` (absent, or truncated to `{}` at the token cap); fail-closed, so a relevant pair counts as a false negative |
| Gate backtest | Share of candidates dropped and relevant pairs lost, per gate, per split; drop share on the full snapshot |
| Cost / latency | From recorded token usage × `config/models.yaml` prices; p50/p95 of recorded `latency_ms` |
| Error analysis | FP/FN by gold category, source, description presence and company; worst cases with rationales |

## LLM layer and record/replay

Models (`config/models.yaml`; ids are config, never code): `haiku-4-5` =
`us.anthropic.claude-haiku-4-5-20251001-v1:0`, `sonnet-4-6` = `us.anthropic.claude-sonnet-4-6`, us-east-1.
One Converse call per pair, built by the pure, unit-tested `build_converse_kwargs`: system prompt with a
`cachePoint`, one user message, the `record_judgment` tool with `toolChoice: auto` for both models,
`maxTokens` 512, no temperature. Effort and thinking fields are **not sent**: a 2026-12-17 `bedrock-check`
via Converse showed neither field accepted for Haiku 4.5 or Sonnet 4.6, so both run at provider defaults.
Throttling, 503s and read timeouts are retryable; validation and access errors are not.

- **Key** = sha256 of the canonical request (model, system, user, tool schema, max_tokens, effort, thinking,
  cache flag). Any substantive edit to the rubric, any template or schema edit, or a parameter change changes every key (the rubric is `.strip()`ped before rendering, so whitespace-only edits at its ends do not).
- **Store**: `evals/recordings/<alias>.jsonl`, append-only, one line per call with the response, pair id,
  prompt version, timestamp and region. No account ids, ARNs, request ids or profile names.
- **Modes** (`NRE_LLM_MODE`): `replay` (default; boto3 is never imported, every miss is collected and reported
  as `RecordingMissing`), `record` (miss → live call → append), `live`. CI forces replay with AWS variables
  blanked, and `pytest-socket` blocks the network in every test.
- **Determinism**: replays are byte-identical; `results.json` uses sorted keys and fixed rounding; CI runs
  `make eval` and fails on any diff in `reports/` or the README. Live calls are not bit-reproducible.

## Reliability

| Concern | Mechanism |
|---|---|
| Rate limiting | Token bucket on requests and tokens per minute, below the account quota; AIMD halves the rate on throttling and recovers additively; shared by all workers. HN has its own limiter |
| Retries | One layer only (`retry_call`: full jitter, honours `Retry-After`, 5 attempts). botocore retries off, httpx has none |
| Idempotency | `article_id` = hash of the canonical URL; `run_id` = date + hash of the pipeline/sources/watchlist config, the model alias and the prompt version (a rubric or model change starts a new run); per-stage `_SUCCESS` markers; LLM calls keyed by request hash, so a resumed record run never re-bills a scored pair |
| Fail-closed scoring | Any non-OK outcome goes to `needs_review.jsonl`, never to `published.jsonl` |
| Fail-closed run | FAILED (nothing published) if the failure rate exceeds 5%, the budget is exceeded or fewer than 50% of sources ingest; DEGRADED publishes and counts failures |
| Budget | `BudgetLedger.ensure()` before each chunk; per-step caps and a $5.00 hard total; raises before spending |
| Alarms | Finalize emits a heartbeat metric; alarm on `Sum < 1` per day with missing data treated as breaching, and on any failed Step Functions execution |

## Cost model (measured)

Bedrock on-demand, us-east-1, `us.` geo profiles, USD per 1M tokens (AWS Price List API, 2026-12-17):

| Model | input | output | cache read | cache write (5 min) | cache minimum |
|---|---|---|---|---|---|
| Haiku 4.5 | 1.10 | 5.50 | 0.11 | 1.375 | 4,096 tokens |
| Sonnet 4.6 | 3.30 | 16.50 | 0.33 | 4.125 | 1,024 tokens |

`global.` profiles list at $1.00 / $5.00 (Haiku 4.5) and $3.00 / $15.00 (Sonnet 4.6), about 9% cheaper; a config switch.

Measured on the 360 golden calls per model (`evals/recordings/ledger.jsonl`): the prompt is about 2.9K input
tokens, of which the cacheable system prefix is about 2.5K. The ~390 uncached tokens on a Sonnet call are mostly not
article text: regressing uncached input on the rendered user-message length over the 360 recordings gives a slope of
0.25 tokens per character (mean 222 characters, so ~56 tokens) and a fixed intercept of ~333 tokens, which fits the
tool definition and tool-use scaffolding (inferred; Bedrock does not itemize it). That prefix is below Haiku's cache minimum and above
Sonnet's, so Haiku never caches (0 of 360 calls) and Sonnet almost always does (359 of 360).

| Model | mean tokens per call | $ per call | $ per 1K pairs | golden set (360) |
|---|---|---|---|---|
| Haiku 4.5 | 2,880 uncached in, 117 out | 0.00381 | 3.81 | $1.37 |
| Sonnet 4.6 | 2,485 cache read + 389 uncached in, 108 out | 0.00391 | 3.91 | $1.41 |

Total live spend about $2.81: the ledger records $2.80 (720 golden calls + four `bedrock-check` calls, $0.02). Two earlier identical check calls (~$0.007 each) were billed but never logged, because the ledger then deduplicated every call by request key. That under-recorded live spend and is fixed: a repeated live call is now appended with `"repeat": true` and counted by `budget_summary`; only record/replay responses served from a recording stay idempotent. The existing ledger file was not rewritten. The full-snapshot run step was not
executed; `$/run` is projected as measured cost per pair × the 310 pairs that pass gates v2.

## Terraform (validated, never applied)

- `infra/modules/pipeline`: S3 bucket (versioned, SSE-S3, public access blocked, `runs/` expire after 90 days);
  five Lambdas (ingest, gate, score, finalize, mark_failed; python3.12, arm64) with 14-day log groups; a STANDARD
  Step Functions machine (Map over score chunks, retries with backoff, `Catch` → MarkFailed); an EventBridge
  Scheduler cron; SNS; two alarms (missing heartbeat, failed execution).
- IAM least privilege: the Lambda role gets logs, S3 on `runs/*`, `s3:ListBucket` on the bucket restricted to the `runs/*` prefix (so `HeadObject` on a missing key returns 404, not 403; the condition is `StringLikeIfExists` because `HeadObject` carries no prefix), and no CloudWatch API grant (the heartbeat is an EMF log line, turned into a metric by CloudWatch Logs), and
  `bedrock:InvokeModel` only on the two inference-profile ARNs and their foundation-model ARNs (conditioned on
  `bedrock:InferenceProfileArn`). No account ids in code: `aws_caller_identity`, `aws_partition`, `aws_region`.
- `infra/modules/github_oidc`: OIDC provider (optional, account singleton) and a GitHub deploy role (output `github_deploy_role_arn`) trusted only for
  `repo:flxglt/news-relevance-evals:environment:prod`, allowed to update the five functions' code and write
  `artifacts/*`, nothing else.
- `infra/envs/{dev,prod}` compose both modules; `allowed_account_ids` and `terraform_role_arn` (the role Terraform itself assumes; not the GitHub deploy role above) are variables without
  defaults; partial S3 backend. CI runs `terraform fmt -check` and `init -backend=false && validate` per env,
  with no credentials. `deploy.yml` is manual-only and shows the OIDC wiring.

### Lambda runtime

The zip built by `deploy.yml` unpacks to `/var/task` with the package, `config/` and `prompts/` side by side. The
code finds its data root from `NRE_ROOT` (default: the repository root, two levels above the package, which would be
`/` inside the zip); Terraform sets `NRE_ROOT=/var/task`. The budget ledger path comes from `NRE_LEDGER_PATH`
(default `evals/recordings/ledger.jsonl`), set to `/tmp/ledger.jsonl` because `/tmp` is the only writable path.
**The budget cap is therefore per execution environment, not global:** each warm Lambda container has its own
ledger and `/tmp` is lost when it is recycled, so concurrent score chunks can together exceed the cap. The
other limits are the run-level failure threshold and Bedrock account quotas. A global cap would
need a shared store (for example a DynamoDB counter with conditional updates); that is future work.

## Distillation

Full protocol: [`distill-plan.md`](distill-plan.md); what was run: [`data/distill/RUNLOG.md`](../data/distill/RUNLOG.md).
Question: how much of Sonnet's model-only F1 does a small local model recover from about 4K teacher labels?

- **Disjoint, free training data.** Historical HN items plus three WordPress paged feeds, same metadata-only rules as
  the snapshot. Every training pair is checked against all golden articles (id, URL, near-duplicate title) and the
  build fails on any remaining overlap. The golden set is read only by that filter, never to tune a student.
- **Opus as teacher, through agent sessions.** Same rubric and labeler protocol as the golden set, so the label
  definition is held fixed. Pass K (480 re-labeled pairs) measures self-consistency; pass G (blind, over the golden
  pairs) is the imitation ceiling. The cost is that teacher and golden labels share a model family, which the README
  states as a caveat.
- **Sampling by tier, corrected by importance weights.** Pairs are tiered from features alone (`none`, `loose`,
  `strict`) and the teacher budget goes to `strict` and `loose`, where the decisions are. That enriches the sample
  relative to the pool, so each pair carries `w = pool_share / sample_share`. Weights are used only to pick
  thresholds and checkpoints on validation, so those choices target the natural mix.
- **Temporal validation split.** The last four weekly windows are `val`. Golden is in the future of the training
  window, and a temporal holdout mimics that shift better than a random one. Learning rate, epoch, threshold and the
  headline seed are chosen on `val` only (weighted F1).
- **Category target, derived relevance.** Students predict the 14 categories (richer supervision, same `Judgment`
  contract as the LLMs), and `p_rel` is the summed probability of the 7 relevant categories. The emitted category is
  the argmax within the side of the threshold, so category and relevance cannot contradict.
- **Qwen is scored by likelihood, not generation.** The 14 category ids are scored as completions (summed token
  log-probs, softmax over the 14, prompt KV cache reused). That gives a probability to threshold and removes
  format failures, which would add a parser and a failure mode unrelated to relevance skill. The LoRA run trains
  on a compact prompt (the rubric prompt is about 2.6K tokens); zero-shot keeps the full rubric.
- **Micro-batch gradient accumulation for the LoRA run.** A full batch of 8 sequences of up to 512 tokens against a
  151K-token vocabulary is one multi-GB Metal command buffer, which macOS's GPU watchdog kills. The step is split
  into micro-batches of 2 whose gradients are averaged, so the effective batch and the optimizer step are unchanged.
  ModernBERT-large uses the same idea (16 x 2).
- **Offline eval.** Students are scored from committed prediction files (pure JSON, no torch), so `make eval` and CI
  stay offline and cheap, as with Bedrock recordings. Student latency is measured locally and excludes the network.
  Slices include an unseen-feed split (RSS feeds absent from training) with bootstrap CIs.

## Ingest counts

A snapshot reports `fetched` before dedup and `articles` after. The committed 2026-12-17 snapshot: 1,037 fetched
→ 913 articles = 5 title duplicates (listed in `duplicates_dropped`) + 119 exact repeats of the same canonical URL
(1,037 − 913 − 5), which were collapsed without a record. The repeats are mostly one Hacker News story returned by
several company queries (707 HN hits vs 594 distinct HN stories in `hn_query_company`); the rest are RSS/HN overlaps,
and the snapshot cannot split them. Snapshots written from now on record the HN part as
`counts_extra.hn_multi_query_merged`. Lambda runs (`stage_ingest`) do not dedup at ingest, so they do not report it.

## CI

`ci.yml` on push and pull request, `contents: read`, no AWS credentials: `make lint typecheck test eval-fixture
eval report-check`, plus a Terraform job (`tf-fmt`, `tf-validate`). `tests/test_cleanroom.py` scans tracked text
files for private terms supplied only through a gitignored file or a CI secret, and skips when neither exists.

## Revision history

- **Sources: GDELT → RSS + HN.** GDELT DOC 2.0 answered 5 of 6 probe requests with 429, so the snapshot uses
  9 publisher RSS feeds plus HN Algolia instead.
- **Models: 5.x → Haiku 4.5 / Sonnet 4.6.** The 5.x models returned AccessDenied on the account used. Effort and
  thinking fields are not sent (provider defaults). Haiku 4.5's 4,096-token cache minimum sits above the
  ~2.5K-token prefix (accepted; the prompt is not padded).
- **Gates: v1 → v2.** v1 lost 32 of the 107 relevant golden pairs (mostly entity and date gates). The golden set
  was split 50/50 and v2 was tuned on dev only: a 7-day lookback grace for RSS "latest N" items, first-party
  domains, executive aliases, per-field vetoes, HN posts of x.com and YouTube links allowed. Test-split loss fell
  from 17 to 7 of 55. Caveat: the v1 report listed every lost title, test ones included, before the split
  existed, so the v2 test numbers may be slightly optimistic. v1 stays selectable in `config/pipeline.yaml`.
- **Distillation added.** Five local students trained on Opus teacher labels and scored on the same golden set;
  the report gains a students section, seed spread, learning curve, unseen-feed slice and teacher agreement.
  Gates and the rubric are unchanged.
