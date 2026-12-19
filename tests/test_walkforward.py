"""Tests for walk-forward validation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading.research import (
    momentum_signal,
    train_test_holdout,
    walk_forward_ensemble,
    walk_forward_momentum,
)


def _data(n: int = 900):
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    closes = pd.Series(100 * np.cumprod(1 + rng.normal(0.0002, 0.01, n)), index=idx)
    volume = pd.Series(rng.uniform(1, 3, n), index=idx)
    return closes, volume


def test_train_test_holdout():
    closes, _ = _data()
    signal = momentum_signal(closes, 24)
    out = train_test_holdout(closes, signal, train_frac=0.7, cost_bps=20)
    assert "is_report" in out and "oos_report" in out
    assert out["split_index"] > 0


def test_walk_forward_momentum_and_ensemble():
    closes, volume = _data()
    mom_folds, mom_eq = walk_forward_momentum(
        closes, train_bars=400, test_bars=100, lookbacks=[12, 24, 48], cost_bps=20
    )
    ens_folds, ens_eq = walk_forward_ensemble(
        closes,
        volume,
        train_bars=400,
        test_bars=100,
        weight_grid=[0.0, 0.5, 1.0],
        cost_bps=20,
    )
    assert len(mom_folds) >= 1
    assert len(ens_folds) >= 1
    assert len(mom_eq) > 0 and len(ens_eq) > 0
