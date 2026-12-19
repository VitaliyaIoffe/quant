from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading.research import performance_metrics
from trading.research.candidates import TrendParams, XsParams, run_weights, trend_weights, xs_weights
from trading.research.journal import Journal
from trading.research.metrics import (
    all_hard_gates_pass,
    evaluate_gates,
    expected_max_sharpe,
    scorecard,
)


def _returns(mu: float, sigma: float, n: int = 3 * 365, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")
    return pd.Series(rng.normal(mu, sigma, n), index=idx)


def test_sharpe_is_arithmetic_mean_over_std():
    r = _returns(0.001, 0.02)
    expected = r.mean() / r.std(ddof=1) * np.sqrt(365)
    assert scorecard(r, periods_per_year=365)["sharpe"] == pytest.approx(expected)
    # legacy report uses ddof=0, otherwise identical
    legacy = performance_metrics(r, r, periods_per_year=365).sharpe
    assert legacy == pytest.approx(r.mean() / r.std(ddof=0) * np.sqrt(365))


def test_legacy_sharpe_no_longer_explodes_on_trending_series():
    # +0.1%/hour with 0.6% vol: true Sharpe ~15.6; old formula gave ~ (e^8.76-1)/0.56 ~ 11,000
    r = _returns(0.001, 0.006, n=3000).rename(None)
    rep = performance_metrics(r, r, periods_per_year=24 * 365)
    assert rep.sharpe == pytest.approx(r.mean() / r.std(ddof=0) * np.sqrt(8760))
    assert rep.sharpe < 30


def test_dsr_penalises_more_trials():
    r = _returns(0.0008, 0.02, seed=1)
    one = scorecard(r, periods_per_year=365, n_trials=1)["dsr"]
    many = scorecard(r, periods_per_year=365, n_trials=200)["dsr"]
    assert many < one
    assert expected_max_sharpe(1, 1000) == 0.0
    assert expected_max_sharpe(100, 1000) > expected_max_sharpe(10, 1000) > 0


def test_cost_robustness_and_gates():
    gross = _returns(0.002, 0.01, seed=2)
    turnover = pd.Series(0.05, index=gross.index)
    net = gross - turnover * 0.002  # 20 bps
    card = scorecard(net, periods_per_year=365, gross_ret=gross, turnover=turnover, benchmark_ret=gross)
    assert card["sharpe_2x_cost"] < card["sharpe"] < card["sharpe_gross"]
    assert card["annual_turnover"] == pytest.approx(0.05 * 365)
    gates = evaluate_gates(card)
    assert set(gates) >= {"sharpe", "dsr", "max_dd", "sharpe_2x_cost"}
    assert gates["beta"]["hard"] is False


def test_missing_metric_fails_gate():
    gates = evaluate_gates({"sharpe": 2.0})
    assert gates["sharpe"]["passed"]
    assert not gates["sharpe_2x_cost"]["passed"]
    assert not all_hard_gates_pass(gates)


def test_journal_roundtrip_and_trial_count(tmp_path):
    j = Journal(tmp_path / "j.db", tmp_path / "art")
    idea = j.add_idea("Test idea", "x predicts y")
    assert j.add_idea("Test idea", "dup") == idea  # idempotent by title
    r = _returns(0.001, 0.02)
    first = j.log_run(idea, "a", r, periods_per_year=365, split="in_sample", params={"k": 1})
    second = j.log_run(idea, "b", r, periods_per_year=365, split="walk_forward")
    assert first.metrics["n_trials"] == 1 and second.metrics["n_trials"] == 2
    assert second.metrics["dsr"] < first.metrics["dsr"]

    exp = j.experiment(first.experiment_id)
    assert exp["params"] == {"k": 1}
    assert j.returns(first.experiment_id)["net_ret"].shape[0] == len(r)
    ideas = j.ideas()
    row = ideas.set_index("id").loc[idea]
    assert row["n_runs"] == 2 and row["status"] == "testing"
    assert row["best_oos_sharpe"] == pytest.approx(second.metrics["sharpe"])
    with pytest.raises(ValueError):
        j.log_run(idea, "c", r, periods_per_year=365, split="nope")
    with pytest.raises(ValueError):
        j.update_idea(idea, status="moon")


def _panel(n=400, k=6, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    rets = rng.normal(0.0005, 0.03, (n, k))
    closes = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=[f"C{i}/USDT" for i in range(k)])
    volume = pd.DataFrame(1e6, index=idx, columns=closes.columns)
    return closes, volume


def test_candidates_have_no_lookahead():
    closes, volume = _panel()
    universe = pd.DataFrame(True, index=closes.index, columns=closes.columns)
    cost = pd.DataFrame(20.0, index=closes.index, columns=closes.columns)
    shocked = closes.copy()
    shocked.iloc[-1] *= 3.0  # a future price must not change any earlier weight
    builders = (
        lambda c: trend_weights(c, universe, TrendParams(universe_n=6)),
        lambda c: xs_weights(c, universe, XsParams(quantile=0.34)),
    )
    for build in builders:
        w, w_shocked = build(closes), build(shocked)
        pd.testing.assert_frame_equal(w.iloc[:-1], w_shocked.iloc[:-1])
        assert np.isfinite(run_weights(closes, w, cost).net_ret).all()


def test_trend_is_long_flat_and_capped():
    closes, volume = _panel()
    universe = pd.DataFrame(True, index=closes.index, columns=closes.columns)
    w = trend_weights(closes, universe, TrendParams(universe_n=6))
    assert (w >= 0).all().all()
    assert (w.sum(axis=1) <= 1.0 + 1e-9).all()
    assert (w <= 0.35 + 1e-9).all().all()


def test_dsr_uses_cross_trial_spread_when_given():
    r = _returns(0.0015, 0.02, seed=5)
    harsh = scorecard(r, periods_per_year=365, n_trials=12)
    similar = scorecard(r, periods_per_year=365, n_trials=12, trial_sharpe_std=0.1)
    assert similar["dsr_hurdle_sharpe"] < harsh["dsr_hurdle_sharpe"]
    assert similar["dsr"] > harsh["dsr"]


def test_walk_forward_picks_on_train_and_charges_switches():
    from trading.research.candidates import PanelRun
    from trading.research.walkforward import fold_dates, walk_forward

    idx = pd.date_range("2021-01-01", "2024-12-31", freq="D", tz="UTC")
    good_early = pd.Series(np.where(idx < pd.Timestamp("2023-01-01", tz="UTC"), 0.002, -0.001), index=idx)
    good_late = -good_early
    rng = np.random.default_rng(0)
    noise = pd.Series(rng.normal(0, 0.005, len(idx)), index=idx)

    def mk(ret, col):
        w = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
        w[col] = 1.0
        return PanelRun(ret + noise, ret + noise, pd.Series(0.0, index=idx), w, pd.Series(1.0, index=idx))

    runs = {"early": mk(good_early, "A"), "late": mk(good_late, "B")}
    folds = fold_dates("2021-01-01", "2025-01-01", train_days=365, test_days=365)
    wf = walk_forward(runs, folds, switch_cost_bps=100)
    chosen = wf.folds.set_index("test_start")["chosen"]
    assert chosen.iloc[0] == "early"  # trained on 2021 -> early looked best
    assert chosen.iloc[-1] == "late"  # trained on 2023 -> late looked best
    switched = wf.folds[wf.folds["switch_turnover"] > 0]
    assert len(switched) == 1 and switched["switch_turnover"].iloc[0] == pytest.approx(2.0)
    # stitched series covers only test windows, no overlap
    assert wf.net_ret.index.min() >= folds[0][1] and wf.net_ret.index.is_unique
    assert set(wf.config_test_sharpes.index) == {"early", "late"}


def test_carry_accounting():
    from trading.research.carry import CarryParams, daily_funding, run_carry

    prints = pd.Series([0.001, 0.001, 0.001],
                       index=pd.to_datetime(["2024-01-01 08:00", "2024-01-01 16:00", "2024-01-02 00:00"], utc=True))
    assert daily_funding(prints).to_dict() == {pd.Timestamp("2024-01-01", tz="UTC"): pytest.approx(0.003)}

    idx = pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC")
    rng = np.random.default_rng(1)
    px = pd.DataFrame({"X/USDT": 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 40)))}, index=idx)
    funding = pd.DataFrame({"X/USDT": 0.0006}, index=idx)  # ~22% APR, always above entry
    cost = pd.DataFrame({"X/USDT": 0.0}, index=idx)
    elig = pd.DataFrame(True, index=idx, columns=px.columns)
    p = CarryParams(lookback_days=3, enter_apr=0.10, exit_apr=0.05, perp_cost_floor_bps=0.0)
    run = run_carry(px, px.copy(), funding, cost, elig, p)  # perp == spot: no basis PnL
    held = run.weights["X/USDT"].shift(1).fillna(0) > 0
    # price moves cancel; only funding / capital_multiple is earned while held
    np.testing.assert_allclose(run.net_ret[held], 0.10 * 0.0006 / 1.5)
    assert (run.net_ret[~held] == 0).all()


def test_truncation_no_lookahead_incl_universe_and_costs():
    """Stronger than the last-bar shock: cut the data at several dates and
    recompute everything (PIT universe, ADV costs, weights). Every weight up
    to the cut must match the full-history run exactly."""
    from trading.research.candidates import universe_and_costs

    closes, volume = _panel()
    rng = np.random.default_rng(3)
    volume = volume * rng.uniform(0.5, 2.0, volume.shape)  # make universe ranking move
    p = TrendParams(universe_n=4)
    u, cost = universe_and_costs(closes, volume, universe_n=4, min_adv_usd=0)
    full = trend_weights(closes, u, p)
    for cut in closes.index[[150, 220, 300]]:
        u_t, cost_t = universe_and_costs(closes.loc[:cut], volume.loc[:cut], universe_n=4, min_adv_usd=0)
        pd.testing.assert_frame_equal(u_t, u.loc[:cut])
        pd.testing.assert_frame_equal(cost_t, cost.loc[:cut])
        pd.testing.assert_frame_equal(trend_weights(closes.loc[:cut], u_t, p), full.loc[:cut])


def _rebal_inputs(n=300, k=6, seed=5):
    closes, volume = _panel(n=n, k=k, seed=seed)
    funding = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    return closes, volume, closes.copy(), funding


def test_rebalancing_no_lookahead():
    from trading.research.rebalancing import RebalParams, run_rebalancing

    closes, volume, perp, funding = _rebal_inputs()
    p = RebalParams(rebal_days=7, short_ratio=0.7, universe_n=4, min_adv_usd=0)
    full = run_rebalancing(closes, volume, perp, funding, p)
    for cut in closes.index[[120, 200]]:
        part = run_rebalancing(closes.loc[:cut], volume.loc[:cut], perp.loc[:cut], funding.loc[:cut], p)
        pd.testing.assert_series_equal(part.net_ret, full.net_ret.loc[:cut])
        pd.testing.assert_frame_equal(part.weights, full.weights.loc[:cut])


def test_rebalancing_earns_premium_on_mean_reverting_pair():
    """Two coins that swap +-20% every day: equal-weight rebalanced keeps
    capturing the swing, buy-and-hold doesn't, so long-rebal/short-drift wins."""
    from trading.research.rebalancing import RebalParams, run_rebalancing

    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    a = 100 * np.cumprod(np.where(np.arange(n) % 2 == 0, 1.2, 1 / 1.2))
    b = 100 * np.cumprod(np.where(np.arange(n) % 2 == 0, 1 / 1.2, 1.2))
    closes = pd.DataFrame({"A/USDT": a, "B/USDT": b}, index=idx)
    volume = pd.DataFrame(1e7, index=idx, columns=closes.columns)
    funding = pd.DataFrame(0.0, index=idx, columns=closes.columns)
    p = RebalParams(rebal_days=1, short_ratio=1.0, universe_n=2, min_adv_usd=0, capital_multiple=1.0)
    run = run_rebalancing(closes, volume, closes.copy(), funding, p)
    live = run.gross_ret.iloc[40:]
    assert live.sum() > 0.05
    # weights: long sums to 1/capital_multiple, short to -short_ratio x long
    w = run.weights.iloc[-1]
    assert w.filter(like=":spot").sum() == pytest.approx(1.0)
    assert w.filter(like=":perp").sum() == pytest.approx(-1.0)


def test_perp_ls_no_lookahead_and_funding_sign():
    from trading.research.perp_ls import (
        FundingLSParams, TrendLSParams, run_funding_ls, run_perp_book, run_trend_ls,
    )

    closes, volume, perp, _ = _rebal_inputs(n=400, k=8, seed=9)
    rng = np.random.default_rng(2)
    funding = pd.DataFrame(rng.normal(0.0001, 0.0003, closes.shape), index=closes.index, columns=closes.columns)
    cases = [
        (run_trend_ls, TrendLSParams(lookbacks=(10, 30), universe_n=6, vol_window=10, port_vol_window=20)),
        (run_funding_ls, FundingLSParams(lookback_days=5, quantile=0.34, universe_n=6)),
    ]
    for fn, p in cases:
        full = fn(closes, volume, perp, funding, p)
        assert (full.weights.abs().sum(axis=1) <= 1.0 + 1e-9).all()
        for cut in closes.index[[200, 320]]:
            part = fn(closes.loc[:cut], volume.loc[:cut], perp.loc[:cut], funding.loc[:cut], p)
            pd.testing.assert_series_equal(part.net_ret, full.net_ret.loc[:cut])

    # flat prices: a short earns positive funding, a long pays it
    idx = closes.index[:10]
    flat = pd.DataFrame(100.0, index=idx, columns=["X/USDT"])
    fund = pd.DataFrame(0.001, index=idx, columns=["X/USDT"])
    zero = pd.DataFrame(0.0, index=idx, columns=["X/USDT"])
    short = run_perp_book(pd.DataFrame(-0.5, index=idx, columns=["X/USDT"]), flat, fund, zero, perp_cost_floor_bps=0)
    np.testing.assert_allclose(short.net_ret.iloc[1:], 0.0005)


def test_equity_strategies_no_lookahead():
    from trading.research.equities import (
        RiskParityParams, SectorParams, TsmomParams, risk_parity_weights, sector_weights, tsmom_weights,
    )

    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2015-01-01", periods=700, tz="UTC")
    names = [f"A{i}" for i in range(6)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (700, 6)), axis=0)), index=idx, columns=names)
    rf = pd.Series(0.0001, index=idx)
    builders = [
        lambda c, r: tsmom_weights(c, r, names, TsmomParams(lookbacks=(63, 126))),
        lambda c, r: sector_weights(c, r, names, SectorParams(lookback=126, top_k=2)),
        lambda c, r: risk_parity_weights(c, r, names, RiskParityParams()),
    ]
    for build in builders:
        full = build(close, rf)
        assert (full.sum(axis=1) <= 1.0 + 1e-9).all()
        for cut in idx[[400, 455, 600]]:
            pd.testing.assert_frame_equal(build(close.loc[:cut], rf.loc[:cut]), full.loc[:cut])


def test_portfolio_layer_uses_only_past_data():
    from trading.research.portfolio import beta_hedge, equal_risk, lever

    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2018-01-01", periods=800, tz="UTC")
    b = pd.Series(rng.normal(0.0004, 0.01, 800), index=idx)
    s = pd.DataFrame({"a": 0.5 * b + rng.normal(0, 0.005, 800), "c": rng.normal(0.0002, 0.003, 800)}, index=idx)
    s.iloc[:300, 1] = np.nan  # a sleeve that starts later
    fns = [
        lambda s, b: equal_risk(s)[0],
        lambda s, b: beta_hedge(s["a"], b)[0],
        lambda s, b: lever(s["a"])[0],
    ]
    for fn in fns:
        full = fn(s, b)
        for cut in idx[[400, 517, 700]]:
            pd.testing.assert_series_equal(fn(s.loc[:cut], b.loc[:cut]), full.loc[:cut], check_names=False)
    # hedge removes most of the beta
    h, beta = beta_hedge(s["a"], b)
    late = slice(idx[400], None)
    assert abs(np.cov(h[late], b[late])[0, 1] / b[late].var()) < 0.1
    w = equal_risk(s)[1]
    assert np.allclose(w.sum(axis=1)[w.sum(axis=1) > 0], 1.0)


def test_perp_ideas_no_lookahead():
    from trading.research.perp_ideas import (
        HourParams, MajorsTrendParams, ReversalParams, run_hours, run_majors_trend, run_reversal,
    )

    closes, volume, perp, _ = _rebal_inputs(n=400, k=8, seed=11)
    rng = np.random.default_rng(4)
    funding = pd.DataFrame(rng.normal(0.0001, 0.0003, closes.shape), index=closes.index, columns=closes.columns)
    a = tuple(closes.columns[:2])
    mt = MajorsTrendParams(assets=a, lookbacks=(10, 30), vol_window=10)
    rv = ReversalParams(lookback=3, universe_n=6, quantile=0.34)
    full_g, full_h = run_majors_trend(perp, funding, mt), run_reversal(closes, volume, perp, funding, rv)
    assert (full_g.weights.abs().sum(axis=1) <= 1.0 + 1e-9).all()
    assert full_g.weights.lt(0).any().any()  # it does short
    for cut in closes.index[[200, 320]]:
        g = run_majors_trend(perp.loc[:cut], funding.loc[:cut], mt)
        h = run_reversal(closes.loc[:cut], volume.loc[:cut], perp.loc[:cut], funding.loc[:cut], rv)
        pd.testing.assert_series_equal(g.net_ret, full_g.net_ret.loc[:cut])
        pd.testing.assert_series_equal(h.net_ret, full_h.net_ret.loc[:cut])

    # time-of-day: only the chosen hour's move counts; a print at 00:00 is paid by the 23:00 holder
    idx = pd.date_range("2024-01-01", periods=72, freq="h", tz="UTC")
    px = pd.Series(100.0, index=idx)
    px[idx.hour == 22] = 101.0                     # +1% in the 22:00 bar, back to 100 at 23:00
    prints = pd.Series(0.001, index=pd.DatetimeIndex([idx[24], idx[48]]))
    r22 = run_hours(px, prints, HourParams(start_hour=22, n_hours=1, cost_bps=0.0))
    assert r22.gross_ret.iloc[0] == pytest.approx(0.01)
    r23 = run_hours(px, prints, HourParams(start_hour=23, n_hours=1, cost_bps=0.0))
    assert r23.gross_ret.iloc[0] == pytest.approx((1 - 1 / 101) * 0 + (100 / 101 - 1 - 0.001), rel=1e-6)


def test_flow_ideas_no_lookahead():
    from trading.research.flow_ideas import (
        FlowParams, MomentumParams, SignalParams, run_signal_book, run_st_momentum, run_taker_flow,
    )

    closes, volume, perp, _ = _rebal_inputs(n=500, k=8, seed=13)
    rng = np.random.default_rng(5)
    idx, cols = closes.index, closes.columns
    funding = pd.DataFrame(rng.normal(0.0001, 0.0003, closes.shape), index=idx, columns=cols)
    qv = pd.DataFrame(rng.uniform(1e6, 2e6, closes.shape), index=idx, columns=cols)
    tb = qv * rng.uniform(0.45, 0.55, closes.shape)
    a = list(cols[:2])
    pos = lambda: pd.DataFrame(np.exp(rng.normal(0, 0.2, (len(idx), 2))), index=idx, columns=a)  # noqa: E731
    data = {"count_long_short_ratio": pos(), "sum_toptrader_long_short_ratio": pos(), "CapMVRVCur": pos(),
            "FlowInExNtv": pos(), "FlowOutExNtv": pos(), "SplyExNtv": pos() + 10}
    sig = [SignalParams(kind=k, assets=tuple(a), window=30) for k in ("retail_fade", "top_follow", "netflow7", "mvrv")]
    runs = [
        lambda c, v, pc, f, d, q, t: run_st_momentum(c, v, pc, f, MomentumParams(lookback=3, universe_n=6, quantile=0.34)),
        lambda c, v, pc, f, d, q, t: run_taker_flow(c, v, pc, f, t, q, FlowParams(lookback=3, base_window=20, universe_n=6,
                                                                                   quantile=0.34)),
    ] + [lambda c, v, pc, f, d, q, t, p=p: run_signal_book(pc, f, d, p) for p in sig]
    for fn in runs:
        full = fn(closes, volume, perp, funding, data, qv, tb)
        assert (full.weights.abs().sum(axis=1) <= 1.0 + 1e-9).all()
        for cut in idx[[380, 450]]:
            part = fn(closes.loc[:cut], volume.loc[:cut], perp.loc[:cut], funding.loc[:cut],
                      {k: v.loc[:cut] for k, v in data.items()}, qv.loc[:cut], tb.loc[:cut])
            pd.testing.assert_series_equal(part.net_ret, full.net_ret.loc[:cut])

    # on-chain values for day D are only used from D+1's decision on
    p = SignalParams(kind="mvrv", assets=tuple(a), window=30)
    from trading.research.flow_ideas import raw_signal
    bumped = dict(data)
    bumped["CapMVRVCur"] = data["CapMVRVCur"].copy()
    bumped["CapMVRVCur"].iloc[400] *= 50
    diff = (raw_signal(bumped, p) - raw_signal(data, p)).abs().sum(axis=1)
    assert diff.iloc[:401].max() == 0 and diff.iloc[401] > 0
