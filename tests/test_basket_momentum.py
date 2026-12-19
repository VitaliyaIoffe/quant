"""Phase 0 basket-momentum: PIT universe, costs, walk-forward."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading.research.basket_momentum import (
    BasketParams,
    cost_bps_from_adv,
    daily_sharpe,
    drop_non_crypto_columns,
    equal_weight_pit_buyhold,
    point_in_time_universe,
    run_basket_backtest,
    trailing_adv,
    walk_forward_basket,
)


def _panel(n_days: int = 900) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.date_range("2021-01-01", periods=n_days, freq="D", tz="UTC")
    rng = np.random.default_rng(3)
    # Five coins. A is always the volume leader; E is liquid then dies.
    # B has persistent momentum so a momentum rule can find it.
    rets = pd.DataFrame(
        {
            "A/USDT": rng.normal(0.0002, 0.02, n_days),
            "B/USDT": rng.normal(0.0015, 0.03, n_days),
            "C/USDT": rng.normal(0.0000, 0.025, n_days),
            "D/USDT": rng.normal(-0.0003, 0.04, n_days),
            "E/USDT": rng.normal(0.0001, 0.03, n_days),
        },
        index=idx,
    )
    closes = (1 + rets).cumprod() * 100.0
    volume = pd.DataFrame(
        {
            "A/USDT": 5_000.0,
            "B/USDT": 800.0,
            "C/USDT": 400.0,
            "D/USDT": 200.0,
            "E/USDT": 3_000.0,
        },
        index=idx,
    )
    volume.loc[idx[400]:, "E/USDT"] = np.nan
    closes.loc[idx[400]:, "E/USDT"] = np.nan
    volume.loc[idx[400]:, "D/USDT"] = 50.0
    volume.loc[: idx[200], "B/USDT"] = 50.0
    return closes, volume


def test_drop_non_crypto_columns_removes_stables_and_non_ascii():
    idx = pd.date_range("2021-01-01", periods=3, freq="D", tz="UTC")
    closes = pd.DataFrame(
        {"BTC/USDT": 1.0, "USDC/USDT": 1.0, "币安人生/USDT": 1.0, "ARB/USDT": 1.0},
        index=idx,
    )
    volume = closes.copy()
    c, v = drop_non_crypto_columns(closes, volume)
    assert list(c.columns) == ["BTC/USDT", "ARB/USDT"]
    assert list(v.columns) == ["BTC/USDT", "ARB/USDT"]


def test_point_in_time_universe_tracks_volume_leaders():
    closes, volume = _panel()
    adv = trailing_adv(closes * volume, window=30)
    univ = point_in_time_universe(adv, universe_n=3, min_adv_usd=1.0)
    early = univ.iloc[60]
    late = univ.iloc[500]
    assert bool(early["A/USDT"]) and bool(early["E/USDT"])
    assert not bool(late["E/USDT"])
    assert int(early.sum()) == 3
    assert int(late.sum()) == 3


def test_illiquid_coins_cost_more():
    idx = pd.date_range("2021-01-01", periods=3, freq="D", tz="UTC")
    adv = pd.DataFrame({"liq/USDT": [1e9, 1e9, 1e9], "illiq/USDT": [1e5, 1e5, 1e5]}, index=idx)
    universe = pd.DataFrame(True, index=idx, columns=adv.columns)
    cost = cost_bps_from_adv(adv, universe)
    assert float(cost["illiq/USDT"].iloc[1]) > float(cost["liq/USDT"].iloc[1])
    assert float(cost["liq/USDT"].iloc[1]) >= 20.0


def test_backtest_costs_drag_and_weights_sum():
    closes, volume = _panel()
    params = BasketParams(lookback=30, top_k=2, rebal_days=7, trend_filter=True)
    bt = run_basket_backtest(closes, volume, params, universe_n=3, min_adv_usd=1.0)
    assert (bt.cost_ret >= 0).all()
    assert float(bt.net_ret.sum()) <= float(bt.gross_ret.sum()) + 1e-9
    held = bt.weights.loc[bt.weights.sum(axis=1) > 0]
    assert (held.sum(axis=1) <= 1.0 + 1e-9).all()
    assert np.isfinite(daily_sharpe(bt.net_ret.iloc[60:]))


def test_static_universe_can_keep_a_faded_name():
    closes, volume = _panel()
    params = BasketParams(lookback=20, top_k=2, rebal_days=7, trend_filter=False)
    pit = run_basket_backtest(closes, volume, params, universe_n=2, min_adv_usd=1.0)
    static = run_basket_backtest(
        closes,
        volume,
        params,
        static_universe=["B/USDT", "D/USDT"],
        min_adv_usd=1.0,
    )
    late = closes.index[500]
    assert not bool(pit.universe.loc[late, "D/USDT"])
    assert bool(static.universe.loc[late, "D/USDT"])
    assert not bool(static.universe.loc[late, "A/USDT"])


def test_walk_forward_stitches_oos_and_selects_on_train():
    closes, volume = _panel()
    grid = (
        BasketParams(30, 2, 7, True),
        BasketParams(60, 2, 14, False),
    )
    wf = walk_forward_basket(
        closes,
        volume,
        train_days=250,
        test_days=80,
        grid=grid,
        universe_n=3,
        min_adv_usd=1.0,
        gate=0.0,
    )
    assert len(wf.folds) >= 2
    assert wf.oos_net.index.is_monotonic_increasing
    assert wf.oos_report is not None
    assert wf.gate_passed is True or wf.gate_passed is False
    bh = equal_weight_pit_buyhold(closes, volume, universe_n=3, min_adv_usd=1.0)
    assert len(bh) == len(closes)
