"""Signal-level tests for TWSQ Alpha adapters (TWSQ itself is optional here)."""

import pandas as pd

from trading.twsq_alphas import (
    donchian_direction,
    sma_trend_direction,
    volatility_regime_trend_direction,
    zscore_reversion_direction,
)


def test_sma_trend_direction_and_warmup():
    closes = pd.Series([float(value) for value in range(1, 11)])
    assert sma_trend_direction(closes, 3, 8) == 1
    assert sma_trend_direction(closes.iloc[:3], 3, 8) == 0


def test_zscore_reversion_enters_and_exits():
    base = pd.Series([100.0] * 19 + [90.0])
    assert zscore_reversion_direction(base, 20, 2.0, 0.5) == 1
    neutral = pd.Series([100.0 + (index % 2) for index in range(19)] + [100.5])
    assert zscore_reversion_direction(neutral, 20, 2.0, 0.5, current_direction=1) == 0


def test_donchian_direction_excludes_current_bar():
    assert donchian_direction(pd.Series([10.0, 11.0, 12.0, 13.0]), 3) == 1
    assert donchian_direction(pd.Series([13.0, 12.0, 11.0, 10.0]), 3) == -1
    assert donchian_direction(pd.Series([10.0, 11.0, 12.0]), 3) == 0


def test_volatility_regime_filter_blocks_quiet_trends():
    quiet_uptrend = pd.Series([100.0 + index * 0.01 for index in range(100)])
    assert volatility_regime_trend_direction(quiet_uptrend, 10, 40, 20, 0.001) == 0
    volatile_uptrend = pd.Series([100.0 + index + (2.0 if index % 2 else -2.0) for index in range(100)])
    assert volatility_regime_trend_direction(volatile_uptrend, 10, 40, 20, 0.001) == 1
