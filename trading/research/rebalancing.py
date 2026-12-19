"""Rebalancing premium: long a rebalanced equal-weight basket, short a drifting one.

Hanicova & Vojtko, "Rebalancing Premium in Cryptocurrencies" (SSRN 3982120),
summarised by Quantpedia. Rebalancing to equal weights keeps selling relative
winners and buying relative losers. When coins are volatile and mean-revert
against each other, the rebalanced basket beats the same basket left to drift.

Implementation (journal idea #8, pre-declared 2026-12-06):

* Universe: PIT top-``universe_n`` spot coins by 30d USD volume, among coins
  that also have a Binance USDT-M perp (the short leg needs one).
* Long leg, spot: equal weight over the current universe, reset every
  ``rebal_days``; holdings drift with prices in between.
* Short leg, perps: equal weight over the universe at each calendar-quarter
  start, then left to drift (buy-and-hold). Its total size is reset daily to
  ``short_ratio`` x the long leg, so the hedge ratio stays fixed.
* Capital: long notional = 1 / ``capital_multiple`` of NAV (the rest backs the
  perp margin), same convention as the carry book.
* Costs per side: spot ADV model on the long leg; perp max(floor, half the spot
  cost) on the short leg; positive funding is earned by the short.

Decisions are made at the close of day t with data up to t; returns from t to
t+1 accrue to them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from trading.research import BPS
from trading.research.basket_momentum import (
    cost_bps_from_adv, dollar_volume, is_crypto_base, point_in_time_universe, trailing_adv,
)
from trading.research.candidates import PanelRun


@dataclass(frozen=True)
class RebalParams:
    rebal_days: int = 1
    short_ratio: float = 0.7
    universe_n: int = 20
    capital_multiple: float = 1.5
    perp_cost_floor_bps: float = 6.0
    min_adv_usd: float = 1e6

    def to_dict(self) -> dict:
        return asdict(self)


def perp_universe(spot_close, spot_volume, perp_close, funding, universe_n, min_adv_usd=1e6):
    """Top-N by trailing spot USD volume among coins with a priced perp that day."""
    cols = [c for c in perp_close.columns if c in spot_close.columns and c in funding.columns]
    idx = spot_close.index
    adv = trailing_adv(dollar_volume(spot_close[cols], spot_volume[cols]))
    has_perp = perp_close[cols].reindex(idx).notna() & funding[cols].reindex(idx).notna()
    adv = adv.where(has_perp)
    drop = [c for c in cols if not is_crypto_base(c.split('/')[0])]
    if drop:
        adv[drop] = np.nan
    univ = point_in_time_universe(adv, universe_n=universe_n, min_adv_usd=min_adv_usd)
    return univ, cost_bps_from_adv(adv, univ), cols


def run_rebalancing(spot_close, spot_volume, perp_close, funding, p: RebalParams) -> PanelRun:
    univ, cost_bps, cols = perp_universe(spot_close, spot_volume, perp_close, funding, p.universe_n, p.min_adv_usd)
    idx = spot_close.index
    s_px = spot_close[cols].to_numpy()
    p_px = perp_close[cols].reindex(idx).to_numpy()
    fund = funding[cols].reindex(idx).fillna(0.0).to_numpy()
    s_ret = np.nan_to_num(spot_close[cols].pct_change(fill_method=None).to_numpy())
    p_ret = np.nan_to_num(perp_close[cols].reindex(idx).pct_change(fill_method=None).to_numpy())
    members = univ.to_numpy()
    cmax = float(np.nanmax(cost_bps.to_numpy()))
    s_cost = np.nan_to_num(cost_bps.ffill().to_numpy(), nan=cmax) * BPS
    p_cost = np.maximum(p.perp_cost_floor_bps * BPS, 0.5 * s_cost)

    quarter = np.asarray(idx.year * 4 + (idx.month - 1) // 3)
    q_start = np.r_[True, quarter[1:] != quarter[:-1]]
    long_budget = 1.0 / p.capital_multiple

    n, k = s_px.shape
    hl = np.zeros(k)  # long spot notional / NAV
    hs = np.zeros(k)  # short perp notional / NAV (negative)
    out_net, out_gross, out_turn = np.zeros(n), np.zeros(n), np.zeros(n)
    wl_hist, ws_hist = np.zeros((n, k)), np.zeros((n, k))
    since_rebal = p.rebal_days  # rebalance the long leg on the first usable day
    short_ready = False
    for t in range(n):
        # 1) returns from t-1 to t on holdings set at close t-1
        pnl = hl @ s_ret[t] + hs @ (p_ret[t] - fund[t])
        hl = hl * (1 + s_ret[t])
        hs = hs * (1 + p_ret[t])
        nav = 1.0 + pnl
        hl, hs = hl / nav, hs / nav

        # 2) trade at close t
        tl, ts = hl.copy(), hs.copy()
        s_ok = np.isfinite(s_px[t])
        p_ok = np.isfinite(p_px[t])
        tl[~s_ok] = 0.0  # can't hold what doesn't trade
        ts[~p_ok] = 0.0
        m = members[t] & s_ok & p_ok
        since_rebal += 1
        if m.any() and since_rebal >= p.rebal_days:
            tl = np.where(m, long_budget / m.sum(), 0.0)
            since_rebal = 0
        if m.any() and (q_start[t] or not short_ready):
            ts = np.where(m, -1.0 / m.sum(), 0.0)  # composition only; scaled below
            short_ready = True
        long_size, short_size = tl.sum(), -ts.sum()
        if short_size > 0:
            ts = ts * (p.short_ratio * long_size / short_size)

        trade_l, trade_s = np.abs(tl - hl), np.abs(ts - hs)
        cost = trade_l @ s_cost[t] + trade_s @ p_cost[t]
        hl, hs = tl, ts
        out_gross[t] = pnl
        out_net[t] = pnl - cost
        out_turn[t] = trade_l.sum() + trade_s.sum()
        wl_hist[t], ws_hist[t] = hl, hs

    weights = pd.concat(
        {"spot": pd.DataFrame(wl_hist, index=idx, columns=cols), "perp": pd.DataFrame(ws_hist, index=idx, columns=cols)},
        axis=1,
    )
    weights.columns = [f"{c}:{leg}" for leg, c in weights.columns]
    return PanelRun(
        net_ret=pd.Series(out_net, index=idx, name="net_ret"),
        gross_ret=pd.Series(out_gross, index=idx, name="gross_ret"),
        turnover=pd.Series(out_turn, index=idx, name="turnover"),
        weights=weights,
        gross_exposure=pd.Series(np.abs(wl_hist).sum(1) + np.abs(ws_hist).sum(1), index=idx),
    )
