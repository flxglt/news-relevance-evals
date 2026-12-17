# Labeling run log

Filled in for the labeling protocol in docs/design.md. Records what was run, not what was intended.
Never write account ids, profile names or emails here.

## Setup

| field | value |
|---|---|
| sample command | `newsrel golden sample --n 360 --seed 7` |
| snapshot | `data/snapshot/2026-12-17` |
| golden pairs file (`data/golden/pairs.jsonl`) sha256 | `2ed136da1c46dc6dfb0c3f6c774805b42b2a8829f8a7760fd07bfc5d89a22a1e` |
| batch label seeds | pass A 101, pass B 202 |
| rubric (`prompts/rubric.md`) sha256 | `2f9b175dc6a864bd218c0c5b7850667a514bd60ec321c8b50ffe518decec3d67` |
| instructions (`labeling/LABELER_INSTRUCTIONS.md`) sha256 | `bb7856524610c88748fc927d55ee6313be52f056a63012aa4fd829c3bd411da6` |

## Labeling sessions

One fresh Claude Code agent session per batch, foreground, given exactly
`labeling/LABELER_INSTRUCTIONS.md` with `{INPUT_CSV}` / `{OUTPUT_CSV}` filled in.

| pass | batch | input | output | model | Claude Code version | date | rows | `labels validate` | notes |
|---|---|---|---|---|---|---|---|---|---|
| A | 1 | `labeling/batches/A_1.csv` | `labeling/batches/A_1.labels.csv` | Claude Opus (`opus` alias) | 2.1.300 | 2026-12-17 | 120 | OK | |
| A | 2 | `labeling/batches/A_2.csv` | `labeling/batches/A_2.labels.csv` | Claude Opus (`opus` alias) | 2.1.300 | 2026-12-17 | 120 | OK | |
| A | 3 | `labeling/batches/A_3.csv` | `labeling/batches/A_3.labels.csv` | Claude Opus (`opus` alias) | 2.1.300 | 2026-12-17 | 120 | OK | |
| B | 1 | `labeling/batches/B_1.csv` | `labeling/batches/B_1.labels.csv` | Claude Opus (`opus` alias) | 2.1.300 | 2026-12-17 | 120 | OK | |
| B | 2 | `labeling/batches/B_2.csv` | `labeling/batches/B_2.labels.csv` | Claude Opus (`opus` alias) | 2.1.300 | 2026-12-17 | 120 | OK | |
| B | 3 | `labeling/batches/B_3.csv` | `labeling/batches/B_3.labels.csv` | Claude Opus (`opus` alias) | 2.1.300 | 2026-12-17 | 120 | OK | |

Checks before moving on:

- [x] Every session saw only its batch, the rubric and the instructions (no other `labeling/` files,
      no recordings, no reports).
- [x] No golden pair had been sent to Bedrock. The only earlier Bedrock calls were the two Haiku 4.5
      `bedrock-check` calls (2026-12-17T18:02Z), which send a fixed synthetic headline, not a golden pair.
      Golden recording started at 2026-12-17T21:17Z (`evals/recordings/ledger.jsonl`).
- [x] `newsrel labels merge` and `newsrel labels agree` ran; `labeling/agreement.json` written.

Merged outputs: `labeling/labels_A.csv` sha256 `a517a8986127fbf85e9875590031d6812dafc8e37f633db93df0b4f9da4b2cda`,
`labeling/labels_B.csv` sha256 `ba26cdd6ff3c85aebb9b24a00fbdb258260ef88edca117bd41529096d9033dd2`.

## Agreement

| metric | value |
|---|---|
| binary raw agreement | 98.3% (Wilson 95% [96.4%, 99.2%]) |
| binary kappa | 0.959 |
| category kappa | 0.844 |
| binary disagreements (adjudicated by Felix) | 6 of 360 |

## Author steps

| step | date | notes |
|---|---|---|
| adjudication (`labeling/adjudication.csv`) | 2026-12-17 | All 6 A≠B binary disagreements resolved. 3 of the 6 are security advisories or flaws (a Microsoft IIS CVE, two Oracle Database flaws); all 3 ruled `product_business` (relevant). sha256 `0f92991dfe8c8454e62511b2655a8a7b05656f384160378db944c40d56aadaca` |
| blind spot-check export (`newsrel review export --n 60 --seed 11`) | 2026-12-17 | 60 rows, stratified by company, no agent or model labels shown |
| blind spot-check import | 2026-12-17 | Blind labels kept verbatim in `labeling/author_review_blind.csv` (sha256 `18dd1e9788a8bb8163a15eeffc281df66b7e99f6a7eda716946c519ee622985c`) |
| author vs consensus: agreement, kappa | 2026-12-17 | **Blind labels:** 48/60 = 80.0% (Wilson 95% [68.2%, 88.2%]), binary κ 0.514, category κ 0.171. After the 5 corrections below: 51/60 = 85.0% (Wilson [73.9%, 91.9%]), binary κ 0.610, category κ 0.212; `make eval` reports both, from `author_review_blind.csv` and `author_review.csv`. Consensus = agent label (`judge_category`: pass A where A≠B) |
| `newsrel golden build` | 2026-12-17 | Uses the corrected `labeling/author_review.csv` (sha256 `a5ab8fdcc8cd46ec478067475f33ef579c97ac5904448dd95299f0e8c09bd788`). `data/golden/golden.jsonl` sha256 `9aed1bf2ac3b513df05f6c8f61923d68d6dc70cba393fbde7831d42767e9e6ff`: 360 items, 107 relevant; label_source judge 295, author_confirmed 54, author_overridden 11 |

## Deviations / incidents

- **Post-unblinding corrections (5 of 60 author labels).** After seeing the consensus, Felix corrected
  five of his own blind labels; each is marked in the `author_note` column of `labeling/author_review.csv`.
  Rows 1, 22, 36 and 37 had judged the article rather than the listed company (e.g. a clinical-LLM paper
  paired with BYD, a TikTok EU fine paired with Amazon). Row 38 (a Microsoft IIS security advisory) was
  changed from `consumer_content` to `product_business` to match his own adjudication of the same pair.
  The golden set uses the corrected labels; agreement is quoted on the blind labels.
- **No security-vulnerability rule in the rubric.** The labelers split on security advisories (3 of the
  6 binary disagreements). The rubric was not changed after labeling, since that would invalidate the
  labels and the recordings.
