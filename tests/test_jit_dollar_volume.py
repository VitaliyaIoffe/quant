from trading.research import jit_liquidity_signal
import numpy as np
import pandas as pd


def test_jit_dollar_volume_variant_runs():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-01-01", periods=200, freq="5min", tz="UTC")
    closes = pd.Series(50_000 * np.cumprod(1 + rng.normal(0, 0.002, 200)), index=idx)
    volume = pd.Series(rng.uniform(1, 5, 200), index=idx)
    # Force a spike
    volume.iloc[150] = 50
    closes.iloc[150] = closes.iloc[149] * 0.97
    sig_vol = jit_liquidity_signal(closes, volume, use_dollar_volume=False)
    sig_dv = jit_liquidity_signal(closes, volume, use_dollar_volume=True)
    assert len(sig_vol) == len(closes)
    assert len(sig_dv) == len(closes)
