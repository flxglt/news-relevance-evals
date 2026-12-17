from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from llm_helpers import ACME, SPECS, make_pair
from newsrel.llm.base import LLMRequest, LLMResponse
from newsrel.llm.budget import BudgetExceeded, BudgetLedger
from newsrel.models import ScoreStatus, Usage
from newsrel.scoring import LLMScorer, ScorerSettings

U = Usage(input_tokens=10, output_tokens=5)


def test_spent_and_per_step(tmp_path: Path) -> None:
    led = BudgetLedger(tmp_path / "l.jsonl", total_cap_usd=5)
    led.record(step="a", model="m", usage=U, cost_usd=0.5, request_key="k1")
    led.record(step="b", model="m", usage=U, cost_usd=0.25, request_key="k2")
    assert led.spent_usd() == pytest.approx(0.75)
    assert led.spent_usd("a") == pytest.approx(0.5)
    assert led.spent_usd("zzz") == 0.0


def test_ensure_step_cap(tmp_path: Path) -> None:
    led = BudgetLedger(tmp_path / "l.jsonl", total_cap_usd=5)
    led.record(step="a", model="m", usage=U, cost_usd=0.2, request_key="k1")
    led.ensure(step="a", projected_usd=0.05, step_cap_usd=0.25)
    with pytest.raises(BudgetExceeded, match="step 'a'"):
        led.ensure(step="a", projected_usd=0.1, step_cap_usd=0.25)


def test_ensure_total_cap(tmp_path: Path) -> None:
    led = BudgetLedger(tmp_path / "l.jsonl", total_cap_usd=1.0)
    led.record(step="a", model="m", usage=U, cost_usd=0.9, request_key="k1")
    with pytest.raises(BudgetExceeded, match="total cap"):
        led.ensure(step="b", projected_usd=0.2, step_cap_usd=10)


def test_ledger_is_append_only_jsonl(tmp_path: Path) -> None:
    p = tmp_path / "sub" / "l.jsonl"
    led = BudgetLedger(p, total_cap_usd=5)
    led.record(step="a", model="m", usage=U, cost_usd=0.1, request_key="k1")
    first = p.read_text()
    led.record(step="a", model="m", usage=U, cost_usd=0.1, request_key="k2")
    second = p.read_text()
    assert second.startswith(first)
    rows = [json.loads(line) for line in second.splitlines()]
    assert [r["request_key"] for r in rows] == ["k1", "k2"]


def test_same_request_key_not_billed_twice(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    led = BudgetLedger(p, total_cap_usd=5)
    led.record(step="a", model="m", usage=U, cost_usd=0.1, request_key="k1")
    led.record(step="a", model="m", usage=U, cost_usd=0.1, request_key="k1")
    assert len(p.read_text().splitlines()) == 1
    reopened = BudgetLedger(p, total_cap_usd=5)
    reopened.record(step="b", model="m", usage=U, cost_usd=0.1, request_key="k1")
    assert reopened.spent_usd() == pytest.approx(0.1)


def test_summary(tmp_path: Path) -> None:
    led = BudgetLedger(tmp_path / "l.jsonl", total_cap_usd=5)
    led.record(step="a", model="m", usage=U, cost_usd=1.0, request_key="k1")
    s = led.summary()
    assert s["calls"] == 1 and s["remaining_usd"] == 4.0 and s["by_step"] == {"a": 1.0}


class CountingProvider:
    name = "counting"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, req: LLMRequest) -> LLMResponse:
        return self.complete_many([req])[0]

    def complete_many(
        self, reqs: Sequence[LLMRequest], *, concurrency: int = 4
    ) -> list[LLMResponse]:
        self.calls += len(reqs)
        raise AssertionError("provider must not be called")


def test_scorer_raises_budget_before_any_provider_call(tmp_path: Path) -> None:
    led = BudgetLedger(tmp_path / "l.jsonl", total_cap_usd=5)
    led.record(step="s", model="m", usage=U, cost_usd=0.5, request_key="k")
    prov = CountingProvider()
    scorer = LLMScorer(
        provider=prov,  # type: ignore[arg-type]
        watchlist=[ACME],
        settings=ScorerSettings(model_alias="haiku-4-5"),
        specs=SPECS,
        ledger=led,
        step="s",
    )
    out = scorer.score([make_pair(1), make_pair(2)])
    assert prov.calls == 0
    assert [o.status for o in out] == [ScoreStatus.BUDGET_EXCEEDED] * 2
    assert all(o.judgment is None for o in out)


def test_scorer_records_cost_in_ledger(tmp_path: Path) -> None:
    class Ok:
        name = "ok"

        def complete(self, req: LLMRequest) -> LLMResponse:
            return self.complete_many([req])[0]

        def complete_many(
            self, reqs: Sequence[LLMRequest], *, concurrency: int = 4
        ) -> list[LLMResponse]:
            from newsrel.llm.base import request_key

            return [
                LLMResponse(
                    request_key=request_key(r),
                    model=r.model,
                    stop_reason="tool_use",
                    tool_input={"rationale": "r", "category": "wrong_entity"},
                    text=None,
                    usage=Usage(input_tokens=1000, output_tokens=100),
                )
                for r in reqs
            ]

    led = BudgetLedger(tmp_path / "l.jsonl", total_cap_usd=5)
    scorer = LLMScorer(
        provider=Ok(),  # type: ignore[arg-type]
        watchlist=[ACME],
        settings=ScorerSettings(model_alias="haiku-4-5"),
        specs=SPECS,
        ledger=led,
        step="record-haiku-4-5",
    )
    out = scorer.score([make_pair(1), make_pair(2)])
    assert all(o.status is ScoreStatus.OK for o in out)
    # 2 calls x (1000*0.11 + 100*0.55)/1e6
    assert led.spent_usd("record-haiku-4-5") == pytest.approx(2 * (1000 * 1.10 + 100 * 5.50) / 1e6)
