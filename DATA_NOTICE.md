# Data notice

The committed data is **metadata only**, collected from public sources for evaluation purposes.

## What is stored

- URL, title, domain, publication date, and the publisher's own RSS `<description>` / `summary`,
  HTML-stripped and truncated to 300 characters or fewer at a word boundary.
- Hacker News items come from the public Algolia HN Search API (URL, title, date).

## Distillation data

`data/distill/` holds 4,080 sampled historical pairs (2026-05-28 to 2026-11-26) from Hacker News (Algolia search)
and the paged WordPress feeds of Electrek, TechCrunch and Ars Technica: URL, title, domain, date and the publisher's
`<description>` truncated to 300 characters or fewer, under the same rules as above. No article bodies. The
teacher labels (`data/distill/teacher/`) are model output (Claude Opus), not publisher content or hand labels.
The larger working pool (about 20K articles) is gitignored and is rebuilt by `make distill-data`.
Trained weights are not committed.

## What is never stored

- Article bodies. The pipeline never fetches an article URL at any stage, and `content:encoded` is never read.
  Unit tests assert that ingest only ever requests feed and API hosts.

## Rights

- Copyright in all headlines and descriptions stays with their publishers. Each record links back to its source.
- Takedown on request: open an issue on the repository and the record will be removed.
- Code is MIT-licensed (see `LICENSE`). The licence does not extend to third-party metadata.

## Collection

- Requests are rate-limited, retried with backoff, and identify themselves with the User-Agent
  `news-relevance-evals/0.1 (+https://github.com/flxglt/news-relevance-evals)`.
- Google News RSS is not used (terms of service). GDELT was tried and rejected for rate-limit reasons.

## Labels

Golden labels are produced by Claude in agent sessions against `prompts/rubric.md`, then adjudicated and
spot-checked by the author. They are not hand labels. See the README for the full statement.
Distillation teacher labels are produced the same way (Claude Opus agent sessions, no author review).
