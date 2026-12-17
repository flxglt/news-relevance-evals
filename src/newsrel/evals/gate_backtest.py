"""Gate backtest: what the deterministic gates drop, and how many relevant items they lose."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from newsrel.models import GateDecision, GateName, GoldenItem


class GateBacktest(BaseModel):
    n: int
    dropped: int
    dropped_pct: float
    relevant_total: int
    relevant_lost: int
    per_gate: dict[
        GateName, tuple[int, int]
    ]  # (dropped, relevant_lost); a pair counts per failing gate
    lost: list[GoldenItem]


def backtest(golden: Sequence[GoldenItem], decisions: Sequence[GateDecision]) -> GateBacktest:
    by_id = {d.pair_id: d for d in decisions}
    missing = [g.pair_id for g in golden if g.pair_id not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} golden pairs have no gate decision, e.g. {missing[:3]}")
    per: dict[GateName, list[int]] = {g: [0, 0] for g in GateName}
    dropped = 0
    lost: list[GoldenItem] = []
    for item in sorted(golden, key=lambda g: g.pair_id):
        d = by_id[item.pair_id]
        if d.passed:
            continue
        dropped += 1
        for gate in d.failed_gates:
            per[gate][0] += 1
            per[gate][1] += int(item.label)
        if item.label:
            lost.append(item)
    n = len(golden)
    return GateBacktest(
        n=n,
        dropped=dropped,
        dropped_pct=dropped / n if n else 0.0,
        relevant_total=sum(1 for g in golden if g.label),
        relevant_lost=len(lost),
        per_gate={g: (v[0], v[1]) for g, v in per.items()},
        lost=lost,
    )
