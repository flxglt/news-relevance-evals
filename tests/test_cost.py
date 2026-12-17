from __future__ import annotations

import pytest

from newsrel.cost import ModelPricing, call_cost_usd, load_models_config, project_cost_usd
from newsrel.models import Usage

SONNET = ModelPricing(input=3.30, output=16.50, cache_read=0.33, cache_write_5m=4.125)
HAIKU = ModelPricing(input=1.10, output=5.50, cache_read=0.11, cache_write_5m=1.375)


def test_call_cost_components() -> None:
    u = Usage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
    )
    assert call_cost_usd(u, SONNET) == pytest.approx(3.30 + 16.50 + 0.33 + 4.125)


def test_call_cost_zero() -> None:
    assert call_cost_usd(Usage(input_tokens=0, output_tokens=0), HAIKU) == 0.0


def test_project_matches_design_expected_sonnet() -> None:
    cost = project_cost_usd(
        360, system_tokens=2150, user_tokens=180, output_tokens=110, p=SONNET, cache_hit_rate=1.0
    )
    assert cost == pytest.approx(1.12, abs=0.01)


def test_project_matches_design_worst_case_sonnet() -> None:
    cost = project_cost_usd(
        360, system_tokens=2150, user_tokens=180, output_tokens=110, p=SONNET, cache_hit_rate=0.0
    )
    assert cost == pytest.approx(3.42, abs=0.01)


def test_project_haiku_golden() -> None:
    cost = project_cost_usd(
        360, system_tokens=2150, user_tokens=180, output_tokens=110, p=HAIKU, cache_hit_rate=0.0
    )
    assert cost == pytest.approx(1.14, abs=0.01)


def test_models_yaml_pricing_and_params() -> None:
    cfg = load_models_config()
    assert set(cfg.models) == {"haiku-4-5", "sonnet-4-6"}
    assert cfg.entry("haiku-4-5").pricing == HAIKU
    assert cfg.entry("sonnet-4-6").pricing == SONNET
    assert cfg.entry("haiku-4-5").inference_profile == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert cfg.entry("sonnet-4-6").inference_profile == "us.anthropic.claude-sonnet-4-6"
    for alias in cfg.models:
        assert not cfg.entry(alias).supports_effort
        assert cfg.entry(alias).thinking_off is None
    assert cfg.entry("haiku-4-5").assumed_cache_hit_rate == 0.0
    assert cfg.budget.total_cap_usd == 5.0


def test_step_caps_fit_the_hard_budget() -> None:
    cfg = load_models_config()
    assert sum(cfg.budget.step_caps.values()) <= cfg.budget.total_cap_usd
    assert cfg.budget.cap_for("record-sonnet-4-6") == 2.0
    # expected spend of both golden recordings fits their step caps
    h = project_cost_usd(
        360, system_tokens=2900, user_tokens=180, output_tokens=110, p=HAIKU, cache_hit_rate=0.0
    )
    s = project_cost_usd(
        360, system_tokens=2900, user_tokens=180, output_tokens=110, p=SONNET, cache_hit_rate=0.95
    )
    assert h < cfg.budget.cap_for("record-haiku-4-5")
    assert s < cfg.budget.cap_for("record-sonnet-4-6")


def test_unknown_alias() -> None:
    with pytest.raises(KeyError, match="unknown model alias"):
        load_models_config().entry("gpt")
