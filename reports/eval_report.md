# Eval report

Golden pairs: 360 (107 relevant, 60 with an author label). Prompt version `f3302713`.

## Quality vs cost

| model | F1 [95% CI] | precision | recall | $/1K pairs | $/run (310 post-gate pairs, gates v2) | p50 | p95 | fmt-fail |
|---|---|---|---|---|---|---|---|---|
| haiku-4-5 | 0.701 [0.621, 0.774] | 0.886 | 0.579 | $3.8096 | $1.18 | 1026 ms | 2839 ms | 0.3% |
| sonnet-4-6 | 0.822 [0.760, 0.874] | 0.900 | 0.757 | $3.9069 | $1.21 | 1368 ms | 2049 ms | 0.0% |

Cost and latency come from recorded token usage and recorded `latency_ms`. `$/1K pairs` is the mean cost per pair scaled to 1000 pairs. `$/run` is the mean cost per pair times 310 pairs: the 822 candidate pairs of the committed snapshot that pass gates v2.

## Precision / recall / F1

Positive = relevant. 95% percentile bootstrap CIs over pairs (2000 resamples, seed 0). Last column is TP/FP/FN/TN.

| model / view | n | precision | recall | F1 | TP/FP/FN/TN |
|---|---|---|---|---|---|
| haiku-4-5 / model-only (all pairs) | 360 | 0.886 [0.804, 0.957] | 0.579 [0.487, 0.670] | 0.701 [0.621, 0.774] | 62/8/45/245 |
| haiku-4-5 / model-only (test split) | 180 | 0.892 [0.778, 0.976] | 0.600 [0.469, 0.721] | 0.717 [0.603, 0.814] | 33/4/22/121 |
| haiku-4-5 / end-to-end, gates v1 (test split) | 180 | 0.885 [0.750, 1.000] | 0.418 [0.288, 0.542] | 0.568 [0.431, 0.682] | 23/3/32/122 |
| haiku-4-5 / end-to-end, gates v2 (test split) | 180 | 0.903 [0.786, 1.000] | 0.509 [0.377, 0.640] | 0.651 [0.522, 0.758] | 28/3/27/122 |
| haiku-4-5 / model-only (dev split) | 180 | 0.879 [0.763, 0.973] | 0.558 [0.420, 0.690] | 0.682 [0.554, 0.789] | 29/4/23/124 |
| haiku-4-5 / end-to-end, gates v1 (dev split) | 180 | 0.885 [0.750, 1.000] | 0.442 [0.310, 0.580] | 0.590 [0.455, 0.707] | 23/3/29/125 |
| haiku-4-5 / end-to-end, gates v2 (dev split) | 180 | 0.903 [0.789, 1.000] | 0.538 [0.404, 0.673] | 0.675 [0.550, 0.785] | 28/3/24/125 |
| haiku-4-5 / author-labeled rows only | 60 | 0.909 [0.692, 1.000] | 0.588 [0.353, 0.824] | 0.714 [0.480, 0.880] | 10/1/7/42 |
| sonnet-4-6 / model-only (all pairs) | 360 | 0.900 [0.833, 0.957] | 0.757 [0.673, 0.837] | 0.822 [0.760, 0.874] | 81/9/26/244 |
| sonnet-4-6 / model-only (test split) | 180 | 0.872 [0.773, 0.959] | 0.745 [0.622, 0.852] | 0.804 [0.713, 0.881] | 41/6/14/119 |
| sonnet-4-6 / end-to-end, gates v1 (test split) | 180 | 0.829 [0.697, 0.943] | 0.527 [0.396, 0.660] | 0.644 [0.523, 0.750] | 29/6/26/119 |
| sonnet-4-6 / end-to-end, gates v2 (test split) | 180 | 0.854 [0.740, 0.953] | 0.636 [0.500, 0.765] | 0.729 [0.614, 0.824] | 35/6/20/119 |
| sonnet-4-6 / model-only (dev split) | 180 | 0.930 [0.846, 1.000] | 0.769 [0.647, 0.879] | 0.842 [0.753, 0.914] | 40/3/12/125 |
| sonnet-4-6 / end-to-end, gates v1 (dev split) | 180 | 0.938 [0.844, 1.000] | 0.577 [0.442, 0.709] | 0.714 [0.594, 0.816] | 30/2/22/126 |
| sonnet-4-6 / end-to-end, gates v2 (dev split) | 180 | 0.951 [0.875, 1.000] | 0.750 [0.627, 0.865] | 0.839 [0.747, 0.909] | 39/2/13/126 |
| sonnet-4-6 / author-labeled rows only | 60 | 0.917 [0.714, 1.000] | 0.647 [0.412, 0.870] | 0.759 [0.545, 0.909] | 11/1/6/42 |

## Paired difference in F1

- sonnet-4-6 minus haiku-4-5: model-only 0.122 [0.058, 0.188], end-to-end (test pairs, gates v2) 0.078 [-0.025, 0.194] (significant at the model-only level).

## Labeler agreement

- Labelers (pass A vs B, n=360): binary agreement 98.3% (Wilson 95% [96.4%, 99.2%]), binary kappa 0.959, category kappa 0.844, 6 binary disagreements.
- Author blind review vs consensus (n=60, blind labels): binary agreement 80.0% (Wilson 95% [68.2%, 88.2%]), binary kappa 0.514, category kappa 0.171.
- Same rows after the author's 5 post-unblinding corrections (the labels the golden set uses): binary agreement 85.0% (Wilson 95% [73.9%, 91.9%]), binary kappa 0.610, category kappa 0.212. Not a blind figure.

## Format failures

- haiku-4-5: 0.3% (1 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=1, ok=359, refused=0
- sonnet-4-6: 0.0% (0 calls without a valid judgment; fail-closed, scored as not relevant). By status: budget_exceeded=0, error=0, invalid_output=0, ok=360, refused=0

## Gate backtest

On the held-out test split (180 of the 360 golden pairs), gates v2 drop **54.4%** of golden pairs (98/180) and lose **7 of 55** relevant pairs (for comparison, v1: 65.6% dropped, 17/55 lost). On the full unlabeled snapshot (822 candidate pairs) the gates drop 71.4% (v1), 62.3% (v2).

Gates v2 were tuned by looking only at the dev split; the test split is the headline. Both splits are a seeded 50/50 draw stratified by company and relevance (`data/golden/split.json`; dev 180, test 180).

| gates | split | n | dropped | dropped % | relevant lost |
|---|---|---|---|---|---|
| **v1** | **test** | 180 | 118 | 65.6% | 17 of 55 |
| **v2** | **test** | 180 | 98 | 54.4% | 7 of 55 |
| v1 | dev | 180 | 119 | 66.1% | 15 of 52 |
| v2 | dev | 180 | 97 | 53.9% | 1 of 52 |
| v1 | all | 360 | 237 | 65.8% | 32 of 107 |
| v2 | all | 360 | 195 | 54.2% | 8 of 107 |

Full unlabeled snapshot (all candidate pairs):

| gates | pairs | passed | dropped % |
|---|---|---|---|
| v1 | 822 | 235 | 71.4% |
| v2 | 822 | 310 | 62.3% |

Per gate (dropped / relevant lost). A pair failing several gates counts under each.

| gate | v1 test | v1 dev | v1 all | v2 test | v2 dev | v2 all |
|---|---|---|---|---|---|---|
| date | 16 / 6 | 12 / 5 | 28 / 11 | 3 / 1 | 3 / 1 | 6 / 2 |
| entity | 101 / 9 | 107 / 8 | 208 / 17 | 92 / 4 | 94 / 0 | 186 / 4 |
| source | 18 / 3 | 14 / 3 | 32 / 6 | 13 / 2 | 8 / 0 | 21 / 2 |

Relevant pairs still lost to gates v2:

- `6363bc920f6ecb5d:intel` [test] (financial_results): Intel Expects Double-Digit PC Decline in 2027 as Memory Prices Continue to Climb
- `78b140974ca37a56:byd` [test] (operations_supply): BYD reaffirms Hungary EV factory, but production slips to 2027
- `b019c73f8edd32f8:oracle` [test] (product_business): End of the Road for Oracle VirtualBox
- `c1566fffb15882e9:micron` [test] (product_business): Micron 5X00 SSDs throttle to 1 MB/s after 65,535 hours due to a 16-bit counter bug
- `d25009dd949340d7:tesla` [test] (partnership_customer): Port of Oakland gets a new charging depot – and 300 Tesla Semis to go with it
- `d37a862fc5cf5cf8:microsoft` [test] (product_business): Microsoft extends Classic Outlook support to 2035 and postpones forced upgrade
- `ed5a5f31e58794f2:tesla` [dev] (product_business): Musk promises Tesla HW3 owners a discount, not the self-driving they paid for
- `f8584d4613552151:nvidia` [test] (legal_regulatory): Maxine Waters questions timeline on some Nvidia disclosures in SEC filings [pdf]

## Error analysis

### haiku-4-5

8 false positives, 45 false negatives (1 of them fail-closed: no valid judgment). 1 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| consumer_content | 1 | 0 |
| financial_results | 0 | 1 |
| leadership_org | 0 | 4 |
| legal_regulatory | 0 | 8 |
| market_commentary | 1 | 0 |
| operations_supply | 0 | 2 |
| opinion_no_news | 2 | 0 |
| other_not_relevant | 2 | 0 |
| partnership_customer | 0 | 2 |
| passing_mention | 1 | 0 |
| product_business | 0 | 24 |
| stale_rehash | 1 | 0 |
| strategy_ma | 0 | 4 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 5 | 32 |
| rss | 3 | 13 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 5 | 32 |
| yes | 3 | 13 |

**By company**

| key | FP | FN |
|---|---|---|
| amazon | 0 | 4 |
| byd | 0 | 3 |
| cloudflare | 0 | 9 |
| intel | 3 | 1 |
| lucid | 0 | 1 |
| micron | 1 | 1 |
| microsoft | 1 | 6 |
| nvidia | 2 | 9 |
| oracle | 0 | 3 |
| rivian | 0 | 2 |
| tesla | 1 | 6 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Free vibe coded project brings GPU enhancement and 10x frame generation to movies and videos on PC | product_business | consumer_content | Free utility for video enhancement is consumer product content, not business news affecting NVIDIA. |
| cloudflare | Clef 2 | product_business | other_not_relevant | Title-only, ambiguous; headline alone insufficient to identify specific business event. |
| rivian | Rivian Autonomy and AI Day 2026 | product_business | other_not_relevant | Title-only, ambiguous. No description; headline alone insufficient to establish specific event or business impact. |
| amazon | Amazon CloudFront Helped Deliver Grand Theft Auto VI to Players | partnership_customer | consumer_content | Game delivery is consumer content; no business impact on Amazon disclosed in headline or metadata. |
| oracle | Oracle said it sold Microsoft's abandoned GPUs | partnership_customer | other_not_relevant | Title-only, ambiguous phrasing about GPU transaction lacks sufficient detail on materiality or business impact. |
| nvidia | Jensen Huang Admitted Sex With More Foreign Women, Prompting Concerns | leadership_org | wrong_entity | Headline concerns Jensen Huang's personal conduct unrelated to NVIDIA business operations or governance. |
| nvidia | California cops arrest cargo thieves accused of stealing Nvidia chips worth $200M | operations_supply | passing_mention | Nvidia is named but not the subject; article is about cargo theft and law enforcement action, not a company development. |
| oracle | Ellison blames hospital differences as lawmakers grill Oracle | legal_regulatory | opinion_no_news | Title-only, ambiguous; no description clarifies whether this reports a new company-specific event or speculative criticism. |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| microsoft | Microsoft: Users may need to reinstall Windows to fix update failures | consumer_content | operations_supply | Microsoft reports Windows update failures requiring reinstallation, an operational issue affecting users and system stability. |
| intel | Leaked Intel Nova Lake ‘die shot’ shows off massive 144 MB game-boosting L3 cache | opinion_no_news | product_business | Leaked product specification for upcoming Intel Nova Lake CPU with new cache architecture signals roadmap progress. |
| nvidia | Lutnick testifies on Megaspeed delay as senators ask, ‘Who knew what and when?’ | opinion_no_news | legal_regulatory | Commerce Secretary testifies on NVIDIA scandal; Senate questions delay in blacklisting Megaspeed by four agencies. |
| micron | Micron's big Apple memory deal is the latest in a string of wins. Now comes the big test | market_commentary | partnership_customer | Headline explicitly names Apple as a major customer win ("big Apple memory deal"), signaling a named partnership material to the business. |
| intel | Intel Contributes Linear Address Space Separation "Lass" Support to KVM | other_not_relevant | product_business | Intel contributes security feature support to KVM hypervisor, a software product development with business impact. |
| intel | IEDM 2026 Unveils TSMC A14, Intel Germanium Nanoribbon and Quantum Focus | passing_mention | product_business | Intel unveils Germanium Nanoribbon technology, a core semiconductor process development. |
| nvidia | ByteDance, Alibaba, Tencent place $35B worth of Nvidia chip orders [Oct 2026] | stale_rehash | partnership_customer | Major customer win: Chinese firms place $35B worth of Nvidia chip orders, a significant named deal. |
| tesla | Insurers Pricing Tesla Miles by Software Version | other_not_relevant | product_business | Headline indicates insurance pricing based on Tesla software versions; suggests product/software impact on Tesla's business model and risk profile. |

### sonnet-4-6

9 false positives, 26 false negatives (0 of them fail-closed: no valid judgment). 0 call(s) without a valid judgment in all, scored as not relevant.

**By gold category**

| key | FP | FN |
|---|---|---|
| financial_results | 0 | 1 |
| leadership_org | 0 | 3 |
| legal_regulatory | 0 | 3 |
| market_commentary | 1 | 0 |
| operations_supply | 0 | 1 |
| opinion_no_news | 4 | 0 |
| other_not_relevant | 1 | 0 |
| partnership_customer | 0 | 1 |
| passing_mention | 2 | 0 |
| product_business | 0 | 17 |
| stale_rehash | 1 | 0 |

**By source**

| key | FP | FN |
|---|---|---|
| hn | 4 | 16 |
| rss | 5 | 10 |

**By has-description**

| key | FP | FN |
|---|---|---|
| no | 4 | 16 |
| yes | 5 | 10 |

**By company**

| key | FP | FN |
|---|---|---|
| amazon | 0 | 1 |
| byd | 0 | 4 |
| cloudflare | 0 | 6 |
| intel | 1 | 1 |
| lucid | 0 | 1 |
| micron | 1 | 0 |
| microsoft | 0 | 2 |
| nvidia | 3 | 6 |
| oracle | 0 | 1 |
| tesla | 3 | 4 |
| tsmc | 1 | 0 |

**Worst false negatives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Free vibe coded project brings GPU enhancement and 10x frame generation to movies and videos on PC | product_business | consumer_content | Article is a consumer-facing how-to/review of a free third-party utility using NVIDIA's SDK, not a company-specific business event. |
| cloudflare | Clef 2 | product_business | other_not_relevant | Title-only, ambiguous; no describable business event, likely developer docs or tool release with insufficient metadata. |
| amazon | Amazon CloudFront Helped Deliver Grand Theft Auto VI to Players | partnership_customer | consumer_content | Amazon CloudFront is featured delivering a consumer game launch; this is consumer/product content without a clear business deal or contract announcement. |
| nvidia | Jensen Huang Admitted Sex With More Foreign Women, Prompting Concerns | leadership_org | other_not_relevant | Headline appears fabricated/sensational personal content about an individual, not a company-specific business event; no reported corporate development. |
| byd | BYD is overhauling the Dolphin with ‘cutting-edge’ technology | product_business | consumer_content | BYD is the principal subject and the article covers a product update/refresh of the Dolphin model, which is product news aimed at consumers. |
| byd | BYD’s new Qin Plus EV is bigger, offers more range, and still starts at $15,000 | product_business | consumer_content | Article is a consumer-oriented product review/feature of BYD's Qin Plus EV, with no clear business impact signal. |
| nvidia | Chip stocks rally ahead of Lutnick's Nvidia grilling | legal_regulatory | passing_mention | Article is about Lutnick's testimony on chip export controls broadly; Nvidia is not the principal subject, just named in headline. |
| byd | BYD’s new SUV looks like a Defender, but it’s cheaper with more power and EV range | product_business | consumer_content | Article is a consumer-facing product review/comparison of BYD's SUV, not a business-impact event. |

**Worst false positives**

| company | title | gold | predicted | rationale |
|---|---|---|---|---|
| nvidia | Government involvement in picking CEOs meets overwhelming opposition, CNBC survey finds | passing_mention | leadership_org | Description mentions government involvement in Nvidia and Jensen Huang's reinstatement as a named company-specific development under scrutiny. |
| tesla | Elon Musk promised Tesla shareholders an AWS. He built it at SpaceX instead | opinion_no_news | strategy_ma | Tesla shut down Dojo in August 2025, failing to deliver promised AWS-style compute business — a named strategic outcome for Tesla. |
| tesla | Tesla spent 2026 quietly quitting the car business | opinion_no_news | strategy_ma | Headline signals a major strategic shift for Tesla away from the car business, with description supporting company-specific strategy analysis. |
| nvidia | Lutnick testifies on Megaspeed delay as senators ask, ‘Who knew what and when?’ | opinion_no_news | legal_regulatory | Senate inquiry into an "Nvidia scandal" involving Commerce's delay blacklisting Megaspeed directly names Nvidia as a principal subject in a legal/regulatory context. |
| micron | Micron's big Apple memory deal is the latest in a string of wins. Now comes the big test | market_commentary | financial_results | Description references a named Apple memory deal and upcoming earnings as key events for Micron. |
| intel | Intel Contributes Linear Address Space Separation "Lass" Support to KVM | other_not_relevant | product_business | Intel contributing LASS support to KVM is a technical/product development event with Intel as the principal subject. |
| tsmc | IEDM 2026 Unveils TSMC A14, Intel Germanium Nanoribbon and Quantum Focus | passing_mention | product_business | TSMC A14 process node is unveiled at IEDM 2026, a new named technology development directly about TSMC. |
| nvidia | ByteDance, Alibaba, Tencent place $35B worth of Nvidia chip orders [Oct 2026] | stale_rehash | partnership_customer | ByteDance, Alibaba, and Tencent placing $35B in chip orders directly names Nvidia as principal subject of a major customer deal. |
