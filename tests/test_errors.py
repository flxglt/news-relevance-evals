from evalkit import golden_item, outcome, pair
from newsrel.evals.errors import error_analysis
from newsrel.models import Category, ScoreStatus, SourceKind


def test_error_analysis_buckets_and_unscored() -> None:
    ps = [
        pair(1, "acme", SourceKind.RSS),
        pair(2, "acme", SourceKind.HN),
        pair(3, "nimbus", SourceKind.HN),
        pair(4, "volt", SourceKind.RSS),
        pair(5, "volt", SourceKind.RSS),
    ]
    gold = [
        golden_item(ps[0], Category.FINANCIAL_RESULTS),
        golden_item(ps[1], Category.PASSING_MENTION),
        golden_item(ps[2], Category.PRODUCT_BUSINESS),
        golden_item(ps[3], Category.WRONG_ENTITY),
        golden_item(ps[4], Category.STRATEGY_MA),
    ]
    outs = [
        outcome(ps[0].pair_id, Category.FINANCIAL_RESULTS),  # TP
        outcome(ps[1].pair_id, Category.PRODUCT_BUSINESS),  # FP
        outcome(ps[2].pair_id, Category.PASSING_MENTION),  # FN
        outcome(ps[3].pair_id, Category.LEGAL_REGULATORY),  # FP
        outcome(ps[4].pair_id, None, status=ScoreStatus.INVALID_OUTPUT),  # unscored
    ]
    ea = error_analysis(gold, outs)
    # the invalid output is fail-closed (predicted not relevant), so it is an FN, as in the matrix
    assert (ea.fp_total, ea.fn_total, ea.n_unscored, ea.n_scored) == (2, 2, 1, 4)
    assert ea.fn_fail_closed == 1
    assert ea.fp.by_gold_category == {"passing_mention": 1, "wrong_entity": 1}
    assert ea.fn.by_gold_category == {"product_business": 1, "strategy_ma": 1}
    assert ea.fp.by_source == {"hn": 1, "rss": 1}
    assert ea.fp.by_company == {"acme": 1, "volt": 1}
    assert ea.worst_fn[0].predicted_category == "passing_mention"
    assert ea.worst_fn[0].gold_category == "product_business"
    assert ea.worst_fn[1].predicted_category == "none (invalid_output)"


def test_top_k_limits_examples() -> None:
    ps = [pair(i) for i in range(1, 6)]
    gold = [golden_item(p, Category.PASSING_MENTION) for p in ps]
    outs = [outcome(p.pair_id, Category.PRODUCT_BUSINESS) for p in ps]
    ea = error_analysis(gold, outs, top_k=2)
    assert ea.fp_total == 5 and len(ea.worst_fp) == 2
