"""Three more crypto ideas on USDT-M perps (all weights decided from data up to the bar they trade after).

G  Majors trend long/short: BTC (or BTC+ETH) only. Multi-horizon trend vote in [-1, 1],
   each asset sized to a target vol, gross <= 1, daily with a 5% no-trade buffer.
H  Short-term cross-sectional reversal: long the top-N coins that fell most over the last
   k days, short those that rose most; dollar-neutral, gross 1, rebalanced every k days.
I  BTC time-of-day: long the BTC perp only during fixed UTC hours, flat otherwise.
   Hourly bars, scored daily. A funding print at time T is paid if the position is held
   during the hour that ends at T.

Perp pnl: w * (ret - funding): longs pay positive funding, shorts receive it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from trading.research import BPS
from trading.research.candidates import DAYS, PanelRun, _rebalance
from trading.research.perp_ls import _tradeable, run_perp_book


# --------------------------------------------------------------------------- G
@dataclass(frozen=True)
class MajorsTrendParams:
    assets: tuple[str, ...] = ("BTC/USDT",)
    lookbacks: tuple[int, ...] = (20, 60, 120)
    target_vol: float = 0.25        # per asset, before the gross cap
    vol_window: int = 30
    max_gross: float = 1.0
    buffer: float = 0.05
    cost_bps: float = 6.0           # per side, taker on the most liquid perps

    def to_dict(self) -> dict:
        return asdict(self)


def majors_trend_weights(perp_close: pd.DataFrame, p: MajorsTrendParams) -> pd.DataFrame:
    px = perp_close[list(p.assets)]
    votes = sum((px.pct_change(lb, fill_method=None) > 0).astype(float) for lb in p.lookbacks) / len(p.lookbacks)
    full = px.notna() & px.shift(max(p.lookbacks)).notna()
    signal = (2 * votes - 1).where(full, 0.0)
    vol = px.pct_change(fill_method=None).rolling(p.vol_window, min_periods=p.vol_window // 2).std() * np.sqrt(DAYS)
    w = (signal * (p.target_vol / vol) / len(p.assets)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    g = w.abs().sum(axis=1)
    w = w.mul((p.max_gross / g).where(g > p.max_gross, 1.0), axis=0)
    return _rebalance(w, 1, p.buffer, p.max_gross)


def run_majors_trend(perp_close: pd.DataFrame, funding: pd.DataFrame, p: MajorsTrendParams) -> PanelRun:
    w = majors_trend_weights(perp_close, p)
    zero = pd.DataFrame(0.0, index=w.index, columns=w.columns)
    return run_perp_book(w, perp_close, funding, zero, perp_cost_floor_bps=p.cost_bps)


# --------------------------------------------------------------------------- H
@dataclass(frozen=True)
class ReversalParams:
    lookback: int = 3
    universe_n: int = 30
    quantile: float = 0.2
    gross: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def reversal_weights(spot_close, spot_volume, perp_close, funding, p: ReversalParams):
    univ, cost, px = _tradeable(spot_close, spot_volume, perp_close, funding, p.universe_n)
    past = px.pct_change(p.lookback, fill_method=None).where(univ)
    pct = past.rank(axis=1, pct=True)
    longs = (pct <= p.quantile).astype(float)       # biggest losers
    shorts = (pct > 1 - p.quantile).astype(float)   # biggest winners
    nl = longs.sum(axis=1).replace(0, np.nan)
    ns = shorts.sum(axis=1).replace(0, np.nan)
    w = longs.div(nl, axis=0).fillna(0.0) * (p.gross / 2) - shorts.div(ns, axis=0).fillna(0.0) * (p.gross / 2)
    return _rebalance(w, p.lookback), cost


def run_reversal(spot_close, spot_volume, perp_close, funding, p: ReversalParams) -> PanelRun:
    w, cost = reversal_weights(spot_close, spot_volume, perp_close, funding, p)
    return run_perp_book(w, perp_close, funding, cost)


# --------------------------------------------------------------------------- I
@dataclass(frozen=True)
class HourParams:
    start_hour: int = 22            # UTC, hour the position opens
    n_hours: int = 1
    cost_bps: float = 6.0

    def to_dict(self) -> dict:
        return asdict(self)


def run_hours(close_1h: pd.Series, funding_prints: pd.Series, p: HourParams) -> PanelRun:
    """``close_1h`` is indexed by bar open time; bar t's return is close[t]/close[t-1h]-1."""
    c = close_1h.asfreq("h")
    ret = c.pct_change(fill_method=None).fillna(0.0)
    h = c.index.hour
    hours = {(p.start_hour + k) % 24 for k in range(p.n_hours)}
    pos = pd.Series(np.isin(h, list(hours)).astype(float), index=c.index)
    # print at T is charged to whoever holds during bar [T-1h, T)
    fund = funding_prints.copy()
    fund.index = fund.index.floor("h") - pd.Timedelta(hours=1)
    fund = fund.groupby(level=0).sum().reindex(c.index).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs())
    pnl = pos * (ret - fund)
    net_h = pnl - turn * p.cost_bps * BPS
    day = c.index.floor("D")
    comp = lambda x: (1 + x).groupby(day).prod() - 1  # noqa: E731
    net, gross = comp(net_h), comp(pnl)
    expo = pos.groupby(day).mean()
    return PanelRun(
        net_ret=net.rename("net_ret"),
        gross_ret=gross.rename("gross_ret"),
        turnover=turn.groupby(day).sum().rename("turnover"),
        # flat at every midnight, so a config switch at a fold boundary trades nothing extra
        weights=pd.DataFrame({"BTC/USDT": 0.0}, index=net.index),
        gross_exposure=expo,
    )
