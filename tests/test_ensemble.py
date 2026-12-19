"""Tests for ensemble weighting and performance tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading.research import (
    build_component_signals,
    combine_signals,
    ensemble_weight_search,
    sharpe_weighted_ensemble,
    strategy_performance_table,
)
from trading.strategies import default_parameters, run_strategy


def _ohlcv(n: int = 250):
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    closes = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, n)), index=idx)
    volume = pd.Series(rng.uniform(1, 3, n), index=idx)
    volume.iloc[180] = 25
    return closes, volume


def test_strategy_performance_table():
    closes, volume = _ohlcv()
    components = build_component_signals(closes, volume)
    table, frames = strategy_performance_table(closes, components, cost_bps=20)
    assert "sharpe" in table.columns
    assert set(frames) == set(components)


def test_ensemble_weight_search_and_combine():
    closes, volume = _ohlcv()
    components = build_component_signals(closes, volume)
    search = ensemble_weight_search(
        closes,
        components,
        include=("momentum", "quiet_burst"),
        weight_grid=[0.0, 0.5, 1.0],
        cost_bps=20,
    )
    assert not search.empty
    assert "w_momentum" in search.columns
    signal = combine_signals(
        {"momentum": components["momentum"], "quiet_burst": components["quiet_burst"]},
        weights={"momentum": 0.8, "quiet_burst": 0.2},
    )
    assert len(signal) == len(closes)


def test_sharpe_weighted_ensemble():
    closes, volume = _ohlcv()
    components = {
        "momentum": build_component_signals(closes, volume)["momentum"],
        "reversal": build_component_signals(closes, volume)["reversal"],
    }
    signal, weights, table = sharpe_weighted_ensemble(closes, components, cost_bps=20)
    assert len(signal) == len(closes)
    assert set(weights) == set(components)


def test_ensemble_strategy_registry():
    closes, volume = _ohlcv()
    result = run_strategy(
        "ensemble",
        closes,
        float(closes.iloc[-1]),
        default_parameters("ensemble"),
        volume=volume,
    )
    assert result.strategy_id == "ensemble"
    assert result.signal in {"BUY", "SELL"}
    assert "score" in result.details
