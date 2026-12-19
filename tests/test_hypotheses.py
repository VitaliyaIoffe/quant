"""Tests for named research hypotheses including JIT liquidity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading.research import (
    hypothesis_tournament,
    jit_liquidity_signal,
    quiet_burst_momentum_signal,
)
from trading.strategies import jit_liquidity, run_strategy


def _ohlcv(n: int = 300):
    rng = np.random.default_rng(42)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    rets = rng.normal(0, 0.01, size=n)
    # inject a crash + volume spike
    rets[200] = -0.08
    closes = pd.Series(100 * np.cumprod(1 + rets), index=idx)
    volume = pd.Series(rng.uniform(1, 2, size=n), index=idx)
    volume.iloc[200] = 20.0
    return closes, volume


def test_jit_signal_fires_on_spike():
    closes, volume = _ohlcv()
    sig = jit_liquidity_signal(closes, volume, vol_mult=3.0, hold_bars=3)
    assert (sig != 0).any()


def test_quiet_burst_signal_runs():
    closes, volume = _ohlcv()
    sig = quiet_burst_momentum_signal(closes, volume)
    assert len(sig) == len(closes)


def test_hypothesis_tournament_ranks():
    closes, volume = _ohlcv()
    table = hypothesis_tournament(closes, volume, cost_bps=20)
    assert "H4_jit_liquidity_fade" in table.index
    assert "sharpe" in table.columns


def test_jit_strategy_registry_uses_volume():
    closes, volume = _ohlcv()
    result = run_strategy(
        "jit_liquidity",
        closes,
        float(closes.iloc[-1]),
        {"vol_window": 48, "vol_mult": 3, "hold_bars": 3, "notional": 1000},
        volume=volume,
    )
    assert result.strategy_id == "jit_liquidity"
    assert result.signal in {"BUY", "SELL"}


def test_parameter_grids_and_blend():
    from trading.research import (
        combine_signals,
        jit_parameter_grid,
        momentum_signal,
        quiet_burst_parameter_grid,
    )

    closes, volume = _ohlcv()
    jit = jit_parameter_grid(
        closes,
        volume,
        vol_mults=[2.0, 3.0],
        hold_bars_list=[1, 3],
        move_quantiles=[0.9],
        cost_bps=20,
    )
    burst = quiet_burst_parameter_grid(
        closes,
        volume,
        burst_mults=[2.0],
        hold_bars_list=[4],
        mom_lookbacks=[3],
        cost_bps=20,
    )
    assert not jit.empty and "sharpe" in jit.columns
    assert not burst.empty
    blended = combine_signals(
        {"a": momentum_signal(closes, 12), "b": jit_liquidity_signal(closes, volume)}
    )
    assert len(blended) == len(closes)
