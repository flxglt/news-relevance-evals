# Eval report

> SYNTHETIC FIXTURE: fictional companies and generated model outputs. These numbers say nothing about real model quality.

Golden pairs: 40 (26 relevant, 10 with an author label). Prompt version `f3302713`.

## Quality vs cost

| model | F1 [95% CI] | precision | recall | $/1K pairs | $/run (35 post-gate pairs, gates v1) | p50 | p95 | fmt-fail |
|---|---|---|---|---|---|---|---|---|
| haiku-4-5 | 0.840 [0.714, 0.933] | 0.875 | 0.808 | $1.1477 | $0.04 | 614 ms | 862 ms | 5.0% |
| sonnet-4-6 | 0.920 [0.829, 0.982] | 0.958 | 0.885 | $3.4648 | $0.12 | 1629 ms | 2030 ms | 0.0% |

Cost and latency come from recorded token usage and recorded `latency_ms`. `$/1K pairs` is the mean cost per pair scaled to 1000 pairs. `$/run` is the mean cost per pair times 35 pairs: the fixture golden pairs that pass the gates (no snapshot in the fixture).

## Precision / recall / F1

Positive = relevant. 95% percentile bootstrap CIs over pairs (2000 resamples, seed 0). Last column is TP/FP/FN/TN.

| model / view | n | precision | recall | F1 | TP/FP/FN/TN |
|---|---|---|---|---|---|
| haiku-4-5 / model-only (all pairs) | 40 | 0.875 [0.731, 1.000] | 0.808 [0.640, 0.958] | 0.840 [0.714, 0.933] | 21/3/5/11 |
| haiku-4-5 / end-to-end (gates + model) | 40 | 0.909 [0.783, 1.000] | 0.769 [0.591, 0.920] | 0.833 [0.698, 0.931] | 20/2/6/12 |
| haiku-4-5 / author-labeled rows only | 10 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 8/0/0/2 |
| sonnet-4-6 / model-only (all pairs) | 40 | 0.958 [0.864, 1.000] | 0.885 [0.750, 1.000] | 0.920 [0.829, 0.982] | 23/1/3/13 |
| sonnet-4-6 / end-to-end (gates + model) | 40 | 1.000 [1.000, 1.000] | 0.846 [0.700, 0.964] | 0.917 [0.824, 0.982] | 22/0/4/14 |
| sonnet-4-6 / author-labeled rows only | 10 | 1.000 [1.000, 1.000] | 0.875 [0.625, 1.000] | 0.933 [0.769, 1.000] | 7/0/1/2 |

## Paired difference in F1

- sonnet-4-6 minus haiku-4-5: model-only 0.080 [-0.041, 0.222], end-to-end (all pairs, gates v1) 0.083 [-0.029, 0.224] (no significant difference at the model-only level).

## Labeler agreement

_No agreement data._

## Format failures

- haiku-4-5: 5.0% (2 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=1, ok=38, refused=1
- sonnet-4-6: 0.0% (0 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=0, ok=40, refused=0

## Gate backtest

Gates v1 drop **12.5%** of golden pairs (5/40) and lose **1 of 26** relevant pairs.

| gates | split | n | dropped | dropped % | relevant lost |
|---|---|---|---|---|---|
| v1 | all | 40 | 5 | 12.5% | 1 of 26 |

Per gate (dropped / relevant lost). A pair failing several gates counts under each.

| gate | v1 all |
|---|---|
| date | 3 / 1 |
| entity | 2 / 0 |
| source | 0 / 0 |

Relevant pairs still lost to gates v1:

- `fx0027:nimbus` (operations_supply): Nimbus Cloud delays new fab as equipment shipments slip

## Error analysis

### haiku-4-5

3 false positives, 5 false negatives (1 of them fail-closed: no valid judgment). 2 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| consumer_content | 1 | 0 |
| financial_results | 0 | 1 |
| leadership_org | 0 | 1 |
| legal_regulatory | 0 | 2 |
| opinion_no_news | 1 | 0 |
| product_business | 0 | 1 |
| stale_rehash | 1 | 0 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 1 | 1 |
| rss | 2 | 4 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 0 | 1 |
| yes | 3 | 4 |

**By company**

| key | FP | FN |
|---|---|---|
| acme | 2 | 2 |
| nimbus | 1 | 3 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| acme | Regulator opens antitrust probe into Acme Silicon | legal_regulatory | passing_mention | Synthetic output. |
| acme | Acme Silicon quarterly revenue misses estimates on weak demand | financial_results | passing_mention | Synthetic output. |
| nimbus | Nimbus Cloud names new chief financial officer | leadership_org | passing_mention | Synthetic output. |
| nimbus | Nimbus Cloud unveils next-generation accelerator for data centers | product_business | none (refused) | No valid judgment; fail-closed. |
| nimbus | Regulator opens antitrust probe into Nimbus Cloud | legal_regulatory | passing_mention | Synthetic output. |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| acme | Best Acme Silicon deals this weekend, plus a hands-on review | consumer_content | product_business | Synthetic output. |
| acme | Rumors swirl about Acme Silicon plans, no sources named | opinion_no_news | product_business | Synthetic output. |
| nimbus | Looking back: Nimbus Cloud and the 2012 downturn | stale_rehash | product_business | Synthetic output. |

### sonnet-4-6

1 false positives, 3 false negatives (0 of them fail-closed: no valid judgment). 0 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| leadership_org | 0 | 1 |
| legal_regulatory | 0 | 1 |
| other_not_relevant | 1 | 0 |
| product_business | 0 | 1 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 1 | 1 |
| rss | 0 | 2 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 0 | 1 |
| yes | 1 | 2 |

**By company**

| key | FP | FN |
|---|---|---|
| acme | 0 | 2 |
| nimbus | 1 | 1 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| acme | Acme Silicon names new chief financial officer | leadership_org | passing_mention | Synthetic output. |
| acme | Acme Silicon settles patent lawsuit for an undisclosed sum | legal_regulatory | passing_mention | Synthetic output. |
| nimbus | Nimbus Cloud unveils next-generation accelerator for data centers | product_business | passing_mention | Synthetic output. |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nimbus | Industry roundup: what the week meant for chips | other_not_relevant | product_business | Synthetic output. |
