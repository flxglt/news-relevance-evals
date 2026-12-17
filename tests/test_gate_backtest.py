import pytest

from evalkit import decision, golden_item, pair
from newsrel.evals.gate_backtest import backtest
from newsrel.models import Category, GateName


def test_backtest_counts_and_attribution() -> None:
    ps = [pair(i) for i in range(1, 7)]
    gold = [
        golden_item(ps[0], Category.FINANCIAL_RESULTS),  # kept
        golden_item(ps[1], Category.PRODUCT_BUSINESS),  # dropped by entity -> lost
        golden_item(ps[2], Category.WRONG_ENTITY),  # dropped by entity (correct)
        golden_item(ps[3], Category.STRATEGY_MA),  # dropped by date+source -> lost
        golden_item(ps[4], Category.PASSING_MENTION),  # kept
        golden_item(ps[5], Category.PASSING_MENTION),  # dropped by date
    ]
    dec = [
        decision(ps[0].pair_id),
        decision(ps[1].pair_id, [GateName.ENTITY]),
        decision(ps[2].pair_id, [GateName.ENTITY]),
        decision(ps[3].pair_id, [GateName.SOURCE, GateName.DATE]),
        decision(ps[4].pair_id),
        decision(ps[5].pair_id, [GateName.DATE]),
    ]
    bt = backtest(gold, dec)
    assert (bt.n, bt.dropped, bt.relevant_total, bt.relevant_lost) == (6, 4, 3, 2)
    assert bt.dropped_pct == pytest.approx(4 / 6)
    assert bt.per_gate[GateName.ENTITY] == (2, 1)
    assert bt.per_gate[GateName.DATE] == (2, 1)
    assert bt.per_gate[GateName.SOURCE] == (1, 1)
    assert [g.pair_id for g in bt.lost] == sorted([ps[1].pair_id, ps[3].pair_id])


def test_backtest_missing_decision_raises() -> None:
    p = pair(1)
    with pytest.raises(ValueError):
        backtest([golden_item(p, Category.OTHER_NOT_RELEVANT)], [])
