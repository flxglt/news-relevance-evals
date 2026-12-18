# Teacher labeling instructions (given verbatim to each Claude Code labeling agent)

You are labeling news metadata for a relevance eval. Do all of this yourself, in this session.

## Inputs

- Rubric: `prompts/rubric.md` — read it fully first. It is the only definition of relevance.
- Rows: `{INPUT_CSV}` — columns `row_no, pair_id, company_id, company_name, company_profile,
  title, domain, published_at, description, source`.

## Hard rules

1. Label from the row's metadata and the rubric only. Do not open URLs, browse, or search.
2. Do not read any other file in `labeling/` (other passes, disagreements), `evals/recordings/`,
   `reports/`, or `data/golden/golden.jsonl`. They would contaminate an independent pass.
3. Label every row, in the given order. Never skip; use `confidence=low` when unsure.
4. `description` may be empty (headline-only rows). Do not invent context.
5. Do not read anything under `data/distill/` except `{INPUT_CSV}`, and nothing under
   `evals/students/`. Other batches and label files would contaminate an independent pass.

## Output

Write `{OUTPUT_CSV}` (UTF-8, header row, RFC 4180 quoting) with exactly these columns:

| column | value |
|---|---|
| `pair_id` | copied from input |
| `category` | one category id from the rubric |
| `confidence` | `high` or `low` |
| `rationale` | one sentence, at most 25 words, naming the deciding rubric rule |

Then run `uv run newsrel labels validate {OUTPUT_CSV} --input {INPUT_CSV}` and fix every error it
reports. Finish by printing the row count and the count per category. Nothing else.
