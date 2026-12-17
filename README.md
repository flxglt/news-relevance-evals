# news-relevance-evals

[![ci](https://github.com/flxglt/news-relevance-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/flxglt/news-relevance-evals/actions/workflows/ci.yml)

Scores public tech/EV headlines for relevance to a 16-company watchlist (deterministic gates, then Claude Haiku 4.5 or Sonnet 4.6 on Amazon Bedrock), measured against 360 pairs labeled by Claude agents and reviewed by the author.

| model | F1 [95% CI], model-only (n=360) | P | R | $/1K pairs | end-to-end F1 on test (n=180) |
|---|---|---|---|---|---|
| Haiku 4.5 | 0.701 [0.621, 0.774] | 0.886 | 0.579 | $3.81 | 0.651 [0.522, 0.758] |
| Sonnet 4.6 | 0.822 [0.760, 0.874] | 0.900 | 0.757 | $3.91 | 0.729 [0.614, 0.824] |

- **Sonnet's lead is significant model-only, not end-to-end.** Paired ΔF1 is +0.122 [0.058, 0.188] on all 360 pairs, almost all of it recall. After the gates, on the 180-pair test split, it is +0.078 [−0.025, 0.194], an interval that crosses zero.
- **Same cost, so pick by quality.** List prices differ 3×; measured cost differs 1.03×. The ~2.5K-token cached prefix clears Sonnet 4.6's 1,024-token cache minimum (359 of 360 calls hit) but not Haiku 4.5's 4,096, so Haiku pays full input price on every call.
- **Gates v2, tuned on the dev split only, lose 7 of 55 relevant test pairs (v1: 17)** while dropping 54.4% of test pairs before any LLM call. The whole study cost about $2.81 in live Bedrock calls; everything replays offline.

End-to-end = gates then model, with gate-dropped pairs counted as not relevant. Brackets are 95% bootstrap CIs. Numbers come from
`reports/results.json` (written by `make eval`) and the spend ledger `evals/recordings/ledger.jsonl`.

## Example

One golden pair (HN, headline only), exactly as the model sees it:

```text
Company: oracle (Oracle)
Headline: Oracle said it sold Microsoft's abandoned GPUs
Source: techcrunch.com
Published: 2026-12-15
Description: (none)
```

Gold label: `partnership_customer` (relevant). The recorded `record_judgment` tool calls:

```json
{"model": "haiku-4-5",  "category": "other_not_relevant",
 "rationale": "Title-only, ambiguous phrasing about GPU transaction lacks sufficient detail on materiality or business impact."}
{"model": "sonnet-4-6", "category": "operations_supply",
 "rationale": "Oracle is the principal subject; selling Microsoft's abandoned GPUs is a specific, new business/operations development for Oracle."}
```

Relevance is derived from one of 14 categories ([`prompts/rubric.md`](prompts/rubric.md)):

| relevant | not relevant |
|---|---|
| `financial_results` `strategy_ma` `leadership_org` `product_business` `partnership_customer` `legal_regulatory` `operations_supply` | `passing_mention` `market_commentary` `consumer_content` `wrong_entity` `opinion_no_news` `stale_rehash` `other_not_relevant` |

## Results

<!-- results:start -->

| model | F1 [95% CI] | precision | recall | $/1K pairs | $/run (310 post-gate pairs, gates v2) | p50 | p95 | fmt-fail |
|---|---|---|---|---|---|---|---|---|
| haiku-4-5 | 0.701 [0.621, 0.774] | 0.886 | 0.579 | $3.8096 | $1.18 | 1026 ms | 2839 ms | 0.3% |
| sonnet-4-6 | 0.822 [0.760, 0.874] | 0.900 | 0.757 | $3.9069 | $1.21 | 1368 ms | 2049 ms | 0.0% |

On the held-out test split (180 of the 360 golden pairs), gates v2 drop **54.4%** of golden pairs (98/180) and lose **7 of 55** relevant pairs (for comparison, v1: 65.6% dropped, 17/55 lost). On the full unlabeled snapshot (822 candidate pairs) the gates drop 71.4% (v1), 62.3% (v2).

- Labelers (pass A vs B, n=360): binary agreement 98.3% (Wilson 95% [96.4%, 99.2%]), binary kappa 0.959, category kappa 0.844, 6 binary disagreements.
- Author blind review vs consensus (n=60, blind labels): binary agreement 80.0% (Wilson 95% [68.2%, 88.2%]), binary kappa 0.514, category kappa 0.171.
- Same rows after the author's 5 post-unblinding corrections (the labels the golden set uses): binary agreement 85.0% (Wilson 95% [73.9%, 91.9%]), binary kappa 0.610, category kappa 0.212. Not a blind figure.
<!-- results:end -->

Per-split tables, the per-gate backtest, the relevant pairs still lost to gates and the error tables are in
[`reports/eval_report.md`](reports/eval_report.md).

## What broke / limitations

- **GDELT rate-limited the probe.** GDELT DOC 2.0 returned 429 on 5 of 6 requests spaced up to 90 s apart. A source that throttles a single probe would not be reproducible for someone cloning the repo, so the snapshot uses 9 publisher RSS feeds plus HN Algolia (free, keyless, dated) instead.
- **Claude 5.x: AccessDenied.** The 5.x models are not enabled on the account used, so the comparison is Haiku 4.5 vs Sonnet 4.6. No effort or thinking fields are sent, so both models run at provider defaults; `bedrock-check` confirmed the Converse + tool-use request shape for both.
- **Haiku 4.5 never caches this prompt.** Its 4,096-token cache minimum is above the ~2.5K-token system prefix. The prompt was left as is, since padding it to force a cache hit would change what is being measured. Cost is reported from recorded token usage rather than list-price ratios, which is how a 3× list gap became 1.03×.
- **Gates v1 threw away 32 of 107 relevant golden pairs,** mostly at the entity gate (17) and the date gate (11). Fix: a seeded 50/50 dev/test split, then gates v2 tuned on dev only (a 7-day lookback grace for RSS "latest N" items, first-party domains, executive aliases, per-field veto patterns, HN posts of x.com and YouTube links allowed). On test, loss fell from 17 to 7 of 55; on dev it fell to 1 of 52, and that gap is the tuning optimism. **Leak:** the v1 report, read before the split existed, listed every lost title, test ones included, so the v2 test numbers may be slightly optimistic. A clean check needs freshly labeled data.
- **The rubric has no rule for security advisories.** 3 of the 6 labeler disagreements were security items (an IIS CVE advisory, two Oracle Database flaws): one pass called them routine, the other product exposure. Felix ruled all three relevant (`product_business`). The rubric was not changed for this run, because any substantive rubric change would invalidate the labels and the recordings; the next version needs an explicit edge rule.
- **Same-family bias.** The labelers and both models are Claude, so shared blind spots inflate agreement. The blind author review mitigates this without eliminating it: it agreed 80.0% with the agent consensus (κ 0.514; category κ 0.171). Treat the agent labels as a strong baseline, not ground truth, and the per-category tables as indicative.
- **Small n.** 107 relevant pairs in all, 55 in the test split. F1 intervals are 0.11 to 0.15 wide on all 360 pairs and up to 0.24 on the test split, which is why the end-to-end gap is not significant.
- **HN dates are submission dates.** An October Reuters story resubmitted to HN in December passes the date gate, and the `(YYYY)` stale-tag check does not catch "[Oct 2026]"; both models then scored it relevant. Not fixed yet: the next step is reading the date from the linked URL's path or from bracketed month-year tags.
- **Title Case headlines defeat case-sensitive aliases** ("Robot Arm Startup"). Context terms and veto patterns mitigate it; the backtest measures what slips through.
- **No near-duplicate (semantic) dedup.**

## Error analysis

From the error tables in `reports/eval_report.md` (fail-closed calls count as false negatives, as in the confusion matrix):

- **The gap is recall on headline-only items.** No HN item in this snapshot has a description. 32 of Haiku's 45 false negatives are HN headlines, against 16 of Sonnet's 26; RSS misses barely move (13 vs 10). Haiku often writes "title-only, ambiguous" and then picks a not-relevant category (the example above), although the rubric tells it to choose the most likely reading. In the recordings Haiku never scores an item relevant once it has flagged it title-only; Sonnet flags far fewer items that way.
- **Product vs. consumer is the largest error class for both models.** Gold `product_business` accounts for 24 of Haiku's 45 false negatives and 17 of Sonnet's 26; the typical miss is a launch read as consumer content (BYD's Qin Plus, a GPU video-enhancement tool for NVIDIA). The rubric straddles this line itself (a new vehicle model is `product_business`, a car software review is `consumer_content`), so part of this is rubric ambiguity rather than model error.
- **Precision is not the problem.** 8 false positives for Haiku and 9 for Sonnet, mostly opinion or commentary pieces whose headline makes a strong company claim ("Tesla spent 2026 quietly quitting the car business"). Haiku's one format failure (prose, then a tool call cut off at the 512-token cap, arriving as `{}`) is one of its 45 false negatives.

## Architecture

```mermaid
flowchart LR
  subgraph Sources["Public sources (metadata only)"]
    RSS[9 publisher RSS feeds]
    HN[HN Algolia API]
  end
  RSS & HN -->|rate-limited fetch,<br/>retry + backoff| ING[Ingest + normalize]
  ING --> DD[Dedup<br/>canonical URL + title]
  DD --> PAIR[Candidate pairs<br/>article x company]
  PAIR --> G1{Source gate}
  G1 -->|pass| G2{Date gate}
  G2 -->|pass| G3{Entity gate}
  G1 & G2 & G3 -->|drop| DROP[(gated_out.jsonl)]
  G3 -->|pass| LLM[LLM relevance scoring<br/>Bedrock Converse + tool schema]
  LLM -->|ok| PUB[(published.jsonl)]
  LLM -->|refusal / invalid / error| REV[(needs_review.jsonl)]
  PUB & REV --> FIN{Finalize<br/>fail-closed}
  FIN -->|heartbeat metric| CW[CloudWatch alarm]
  subgraph Eval["Offline eval (CI)"]
    GOLD[(golden.jsonl)] --> EV[metrics + bootstrap + cost + errors]
    REC[(recordings/*.jsonl)] --> RP[Replay provider] --> EV
  end
```

| Stage | What it does | Why it exists | Cost |
|---|---|---|---|
| Ingest | 9 publisher RSS feeds plus per-company HN Algolia queries, rate-limited, retried | Reliable, dated, free sources | $0 |
| Dedup | Canonical URL, then normalized title | Same story from several feeds is scored once | $0 |
| Pair | (article, company) candidates by recall-oriented mention match | The unit of judgment is the pair | $0 |
| Source gate | Domain / URL deny list | Drop known noise cheaply | $0 |
| Date gate | Window check, missing date fails closed, stale "(YYYY)" tags | Old items in "latest N" feeds | $0 |
| Entity gate | Word-boundary aliases, case-sensitive aliases need context terms, veto patterns | Ambiguous names (Arm, Oracle, Lucid, Micron, Tesla) | $0 |
| LLM scoring | Bedrock Converse, tool-schema output, cached system prompt | The relevance judgment | $3.81 (Haiku 4.5) / $3.91 (Sonnet 4.6) per 1K pairs |
| Finalize | Failure-rate, budget and source-health checks | Publish nothing rather than publish wrong | $0 |

Design detail (sources, watchlist, rubric, record/replay, reliability, cost model, Terraform): [`docs/design.md`](docs/design.md).

## Design choices

- **Gates before the LLM.** Deterministic gates are free and testable; the backtest reports what they drop and which relevant pairs they lose.
- **Binary relevance is derived** from the 14 categories above, plus a one-sentence rationale, so label and verdict cannot contradict each other. One rubric file feeds both the scorer and the labelers.
- **Tool-schema output.** The model must call `record_judgment` (rationale, category). No call or an invalid call is a failure, never a guess.
- **Prompt caching.** The rubric and watchlist sit in a cached system prefix of ~2.5K tokens; the uncached remainder is ~390 tokens per Sonnet call, of which only ~56 are article text and ~330 are a fixed per-call overhead that fits the tool definition and tool-use scaffolding (regression over the 360 recordings; the split is inferred, not reported by Bedrock). Only Sonnet clears its cache minimum: 0 of 360 Haiku calls and 359 of 360 Sonnet calls read the cache. The prompt is not padded to force a hit.
- **One retry layer.** botocore retries are off and httpx has none, so retries never multiply. A shared token-bucket limiter halves its rate on throttling and recovers on success.
- **Fail-closed.** Non-OK outcomes go to `needs_review.jsonl`, not to published, and count as not relevant in the eval. A run that breaches the failure threshold publishes nothing.

## Eval method

The golden set is 360 (article, company) pairs drawn **before gates** from the deduped snapshot (seeded, stratified by company,
at most 30 per company, with a floor of HN and RSS items per sector), so the gate backtest is unbiased. Labeling finished before any golden pair was sent to Bedrock, so no labeler saw model output.

> **Labels.** 360 pairs, labeled twice by Claude Opus (Claude Code `opus` model alias, Claude Code 2.1.300) in six agent sessions:
> two independent passes of 3 × 120 rows against `prompts/rubric.md`, with no access to model outputs (binary agreement 98.3%,
> κ = 0.959; category κ = 0.844). Felix adjudicated all 6 binary disagreements and blind-reviewed a random 60 (blind agreement
> with the agent consensus 80.0%, Wilson 95% [68.2%, 88.2%], κ = 0.514). Not hand-labeled. Same-family bias is possible (the
> labeler and the models under test are all Claude), so metrics are also reported on the 60 author-labeled rows alone
> (Haiku F1 0.714 [0.480, 0.880], Sonnet 0.759 [0.545, 0.909]: same ordering, overlapping intervals).

**Correction after unblinding.** Comparing against the consensus showed that 4 of Felix's 60 blind labels had judged the article
rather than the listed company (for example a clinical-LLM paper paired with BYD, a TikTok EU fine paired with Amazon), and a fifth
contradicted his own adjudication of the same pair (an IIS security advisory). He corrected those 5. The golden set uses the corrected
labels; the blind originals are kept in `labeling/author_review_blind.csv`. The Results block reports agreement on the blind labels
and, separately and labeled as such, after the corrections (85.0%, κ 0.610). Sessions, seeds and sha256s: [`labeling/RUNLOG.md`](labeling/RUNLOG.md).

Metrics, all offline and seeded:

- Precision, recall and F1 (positive = relevant), per model, model-only on all 360 pairs and **end-to-end** (gate-dropped pairs count as predicted negative).
- 95% percentile-bootstrap CIs over pairs (2,000 resamples) and a **paired** bootstrap for ΔF1 between models. "No significant difference" is a valid result.
- A seeded 50/50 dev/test split (stratified by company and relevance, `data/golden/split.json`). Gate changes were tuned on dev; test is the headline for anything end-to-end.
- Labeler agreement: Cohen's κ (binary and category), author-vs-consensus κ, Wilson intervals.
- Format-failure rate, cost per 1K pairs and per run, p50/p95 latency.

LLM calls are recorded once against Bedrock and replayed byte-identically afterwards, keyed by a hash of the full request. Change the rubric, schema or any parameter and
`make eval` fails with the list of missing keys rather than scoring with stale outputs. Live runs are not bit-reproducible; replays are.

## Tradeoffs

- **Haiku vs Sonnet: with caching, Sonnet costs about the same as Haiku here, so pick by quality.** List price is 3.0× (per 1M tokens in/out, `us.` profiles: Haiku 4.5 $1.10/$5.50, Sonnet 4.6 $3.30/$16.50); measured cost is 1.03× ($3.81 vs $3.91 per 1K pairs) because only Sonnet caches the prefix. Sonnet buys +0.122 model-only F1 for about $0.10 per 1K pairs. Haiku would win once the prefix grows past 4,096 tokens (a bigger watchlist, few-shot examples): Haiku then caches too and the 3× ratio returns. It might also win under Bedrock batch inference, which is priced at a discount to on-demand (not used or tested here). Haiku is not faster at the tail: p50 1026 ms vs 1368 ms, but p95 2839 ms vs 2049 ms.
- **Gates trade recall for cost, and at this volume the cost side is small.** On the 822-pair snapshot, gates v2 keep 310 pairs, saving about $2 of scoring per snapshot (512 pairs at ~$3.9 per 1K). On the test split they cost Sonnet 0.075 F1 (0.804 model-only, 0.729 end-to-end). They earn their place at higher volume or with a pricier model, and the date gate enforces the window, which the model does not.
- **`us.` vs `global.` inference profiles.** `us.` profiles were used. `global.` profiles list at $1.00/$5.00 (Haiku 4.5) and $3.00/$15.00 (Sonnet 4.6), about 9% cheaper (AWS Price List API, 2026-12-17); switching is a config change.
- **Headline-only HN items.** No description, so the model sees less, and that is where most misses are. Fetching bodies is out of scope by design (licensing).

## Reliability

Token-bucket limiter on requests and tokens with AIMD on throttling; one retry layer with full jitter honoring `Retry-After`;
idempotent stages (run id = date + config hash, per-stage `_SUCCESS` markers); fail-closed scoring and finalize; hard spend caps checked before each chunk;
a heartbeat metric whose absence raises an alarm (missing data counts as breaching).

## Infra

Terraform in `infra/`: a `pipeline` module (S3, five Lambdas, Step Functions, EventBridge Scheduler, SNS, two alarms) and a `github_oidc` module, composed by `envs/dev` and `envs/prod`.
The Lambda role may call `bedrock:InvokeModel` only on the two named inference profiles and their foundation models. Deploys use GitHub OIDC with a role scoped to one repo and environment.
Validated in CI with no backend and no AWS credentials; **never deployed**.

## Reproduce

Offline, no AWS, no keys:

```bash
make setup && make eval
```

Live (your own AWS profile with Bedrock model access; the budget ledger caps spend at $5, and this study used about $2.81):

```bash
AWS_PROFILE=<yours> AWS_REGION=us-east-1 make bedrock-check record
```

## Data and licensing

Metadata only (URL, title, domain, date, truncated publisher description); article bodies are never fetched. See [DATA_NOTICE.md](DATA_NOTICE.md). Code is MIT, see [LICENSE](LICENSE).

## Glossary

`label_source` values on golden items:

- `judge`: the two Claude passes agreed (agent consensus, not a separate API judge).
- `author_confirmed`: the author's label (adjudication or spot-check) matched the consensus.
- `author_overridden`: the author's label differed and replaced the consensus.

Felix · [github.com/flxglt](https://github.com/flxglt)
