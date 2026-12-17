# Relevance rubric (v1)

Single source of truth. Rendered verbatim into the Bedrock scorer system prompt AND given verbatim
to the Claude Code labeling agents. Any edit changes every request key (recordings must be re-made)
and invalidates the golden labels (re-label or document the delta).

## Reader

An analyst who tracks the watchlist companies as business accounts. They want to know when
something changes at the company: money, strategy, people, products that move the business,
deals, legal/regulatory exposure, operations. They do not want market chatter or consumer content.

## Input you see

One (article, company) pair: headline, source domain, date, and, when the publisher provides one,
a short description. You never see the article body. Judge the most likely reading of the
metadata; do not assume facts that are not there.

## Decision

An article is RELEVANT for a company only if all three hold:

1. **Subject test.** The company is a principal subject: named in the headline, or the main
   clause of the description is about it. Being one item in a list, a comparison, or an aside fails.
2. **Event test.** It reports a new, company-specific development (or a direct, named effect on the
   company) that fits one of the relevant categories below.
3. **Not excluded.** None of the exclusion categories applies.

Otherwise it is NOT RELEVANT. When torn between two categories, pick the more specific one.

## Relevant categories

| Category | Covers | Example headline shape |
|---|---|---|
| `financial_results` | earnings, guidance, revenue/margin disclosures, capital raises, buybacks, credit ratings | "X raises full-year outlook as data-center sales jump" |
| `strategy_ma` | acquisitions, divestitures, investments in/by the company, spin-offs, major strategic shifts | "X agrees to buy Y for $2B" |
| `leadership_org` | executive/board changes, layoffs, reorganizations, hiring freezes, labor actions | "X names new CFO", "X to cut 5% of staff" |
| `product_business` | launches, roadmaps, pricing changes with clear business impact (new chip, cloud region, vehicle model) | "X unveils next-gen accelerator, ships Q3" |
| `partnership_customer` | named partnerships, supply agreements, major customer wins/losses, contracts | "X signs multiyear deal to supply Z" |
| `legal_regulatory` | lawsuits, antitrust, export controls naming the company, investigations, recalls, fines | "Regulator opens probe into X" |
| `operations_supply` | fabs/factories/data centers, capex, supply chain, outages, production numbers, deliveries | "X delays new fab", "X Q4 deliveries fall 8%" |

## Not-relevant categories

| Category | Covers |
|---|---|
| `passing_mention` | company named but not the subject (listicles, roundups, competitor-focused pieces) |
| `market_commentary` | stock moves, price targets, "is X a buy", valuation takes, fund flows, with no new company event |
| `consumer_content` | reviews, deals/discounts, how-tos, tips, gaming/entertainment content about a product |
| `wrong_entity` | a different thing with the same name (Nikola Tesla, a robot arm, micron as a unit, Amazon river) |
| `opinion_no_news` | op-eds, explainers, speculation, rumor round-ups without a new reported fact |
| `stale_rehash` | resurfaced old stories, anniversaries, "(2019)"-style reposts, retrospectives |
| `other_not_relevant` | anything else that fails the decision rules |

## Edge rules

- A stock-move headline that names its cause ("X falls after export ban widens") is about the
  cause: classify by the cause (`legal_regulatory` here), not `market_commentary`.
- Industry-wide news (e.g., new export rules) is relevant only for companies named as directly affected.
- A deal between two watchlist companies is relevant for both.
- Product news aimed at consumers (a phone feature, a game, a car software update review) is
  `consumer_content` unless the headline signals business impact (pricing strategy, volumes, recall).
- Title-only and ambiguous: choose the most likely reading and say "title-only, ambiguous" in the rationale.

## Output

- `rationale`: one sentence, at most 25 words, naming the deciding rule.
- `category`: exactly one category id from the tables above. Relevance is derived from the category.
