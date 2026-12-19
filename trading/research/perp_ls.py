"""Long/short books on USDT-M perps: ideas meant to earn in falling markets.

Both legs trade perps. pnl_t = sum_i w_{i,t-1} * (perp_ret_{i,t} - funding_{i,t}):
a long pays positive funding, a short receives it (and pays when funding is
negative). Costs per side: max(``perp_cost_floor_bps``, half the spot ADV cost),
taker execution, since these trades are signal-driven.

Weights are decided at the close of day t from data up to t.

D  Trend long/short: the multi-horizon trend vote mapped to [-1, 1], inverse-vol
   shaped, scaled to a target book vol, gross <= 1, weekly rebalance.
F  Funding long/short: short the highest trailing funding (crowded longs), long
   the lowest; equal weight, gross 1, weekly rebalance. Earns the funding spread
   on both legs and bets that crowded coins underperform.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from trading.research import BPS
from trading.research.candidates import DAYS, PanelRun, _book_vol, _rebalance
from trading.research.rebalancing import perp_universe


def run_perp_book(weights: pd.DataFrame, perp_close: pd.DataFrame, funding: pd.DataFrame,
                  spot_cost_bps: pd.DataFrame, perp_cost_floor_bps: float = 6.0) -> PanelRun:
    idx, cols = weights.index, weights.columns
    pos = weights.shift(1).fillna(0.0)
    ret = perp_close[cols].reindex(idx).pct_change(fill_method=None).fillna(0.0)
    fund = funding[cols].reindex(idx).fillna(0.0)
    gross = (pos * (ret - fund)).sum(axis=1)
    delta = pos.diff().abs()
    delta.iloc[0] = pos.iloc[0].abs()
    s_cost = spot_cost_bps[cols].reindex(idx).ffill()
    s_cost = s_cost.fillna(float(np.nanmax(s_cost.to_numpy())) if s_cost.notna().any().any() else 50.0)
    p_cost = np.maximum(perp_cost_floor_bps, 0.5 * s_cost) * BPS
    cost = (delta * p_cost).sum(axis=1)
    return PanelRun(
        net_ret=(gross - cost).rename("net_ret"),
        gross_ret=gross.rename("gross_ret"),
        turnover=delta.sum(axis=1).rename("turnover"),
        weights=weights,
        gross_exposure=pos.abs().sum(axis=1),
    )


def _tradeable(spot_close, spot_volume, perp_close, funding, universe_n):
    univ, cost, cols = perp_universe(spot_close, spot_volume, perp_close, funding, universe_n)
    idx = spot_close.index
    px = perp_close[cols].reindex(idx)
    return univ & px.notna(), cost, px


# --------------------------------------------------------------------------- D
@dataclass(frozen=True)
class TrendLSParams:
    lookbacks: tuple[int, ...] = (20, 60, 120)
    universe_n: int = 20
    vol_window: int = 30
    target_vol: float = 0.20
    max_gross: float = 1.0
    max_weight: float = 0.20
    rebal_days: int = 7
    buffer: float = 0.02
    port_vol_window: int = 60

    def to_dict(self) -> dict:
        return asdict(self)


def trend_ls_weights(spot_close, spot_volume, perp_close, funding, p: TrendLSParams):
    univ, cost, px = _tradeable(spot_close, spot_volume, perp_close, funding, p.universe_n)
    votes = sum((px.pct_change(lb, fill_method=None) > 0).astype(float) for lb in p.lookbacks) / len(p.lookbacks)
    # a missing lookback return counts as "not up": require full history instead
    full = px.notna() & px.shift(max(p.lookbacks)).notna()
    signal = (2 * votes - 1).where(univ & full, 0.0)
    rets = px.pct_change(fill_method=None)
    vol = rets.rolling(p.vol_window, min_periods=p.vol_window // 2).std() * np.sqrt(DAYS)
    raw = (signal / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    shape = raw.div(raw.abs().sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    bv = _book_vol(shape, rets, p.port_vol_window)
    w = shape.mul((p.target_vol / bv).replace([np.inf, -np.inf], np.nan).fillna(0.0), axis=0)
    w = w.clip(lower=-p.max_weight, upper=p.max_weight)
    g = w.abs().sum(axis=1)
    w = w.mul((p.max_gross / g).where(g > p.max_gross, 1.0), axis=0)
    return _rebalance(w, p.rebal_days, p.buffer, p.max_gross), cost


# --------------------------------------------------------------------------- F
@dataclass(frozen=True)
class FundingLSParams:
    lookback_days: int = 7
    quantile: float = 0.2
    universe_n: int = 30
    rebal_days: int = 7
    gross: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def funding_ls_weights(spot_close, spot_volume, perp_close, funding, p: FundingLSParams):
    univ, cost, px = _tradeable(spot_close, spot_volume, perp_close, funding, p.universe_n)
    f = funding[px.columns].reindex(px.index)
    sig = f.rolling(p.lookback_days, min_periods=p.lookback_days).mean().where(univ)
    pct = sig.rank(axis=1, pct=True)
    shorts = (pct > 1 - p.quantile).astype(float)
    longs = (pct <= p.quantile).astype(float)
    nl = longs.sum(axis=1).replace(0, np.nan)
    ns = shorts.sum(axis=1).replace(0, np.nan)
    w = longs.div(nl, axis=0).fillna(0.0) * (p.gross / 2) - shorts.div(ns, axis=0).fillna(0.0) * (p.gross / 2)
    return _rebalance(w, p.rebal_days), cost


def run_trend_ls(spot_close, spot_volume, perp_close, funding, p: TrendLSParams) -> PanelRun:
    w, cost = trend_ls_weights(spot_close, spot_volume, perp_close, funding, p)
    return run_perp_book(w, perp_close, funding, cost)


def run_funding_ls(spot_close, spot_volume, perp_close, funding, p: FundingLSParams) -> PanelRun:
    w, cost = funding_ls_weights(spot_close, spot_volume, perp_close, funding, p)
    return run_perp_book(w, perp_close, funding, cost)
