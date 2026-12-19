"""Equity / ETF strategies on daily total-return closes (Yahoo, auto-adjusted).

Returns are reported in excess of the 3-month T-bill (^IRX): a fully funded
book earns w.r + (1 - sum w).rf, so excess = w.(r - rf) - costs. Sharpe on
these is the standard excess-return Sharpe, at 252 periods a year.

Weights are decided at the close of the last trading day of each month, from
data up to that close, and held from the next day.

E1 Cross-asset time-series momentum (Moskowitz, Ooi & Pedersen 2012), long/flat.
E2 Sector momentum: top-k of 9 SPDR sectors by 12-1 / 6-1 month return,
   absolute filter vs T-bills (Faber; Antonacci dual momentum).
E3 Risk parity (inverse volatility) across asset classes, always invested.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from trading.research import BPS
from trading.research.candidates import PanelRun

TDAYS = 252
ROOT_DATA = "data/equities/etf_daily.pkl"


def load_etfs(path: str = ROOT_DATA):
    d = pd.read_pickle(path)
    close = d["close"]
    rf_daily = (close["^IRX"].ffill() / 100 / TDAYS).shift(1).fillna(0.0)  # yesterday's quoted yield
    return close, rf_daily, d["assets"], d["sectors"]


def _month_end_mask(index: pd.DatetimeIndex) -> pd.Series:
    per = index.year * 12 + index.month
    last = np.r_[per[1:] != per[:-1], True]
    return pd.Series(last, index=index)


def _monthly(weights: pd.DataFrame) -> pd.DataFrame:
    """Keep month-end decisions and hold them until the next month end. The
    final bar counts as a month end only if the next business day is in a new
    month, so a sample cut mid-month decides the same way as the full one."""
    m = _month_end_mask(weights.index)
    last = weights.index[-1]
    m.iloc[-1] = (last + pd.offsets.BDay(1)).month != last.month
    return weights.where(m, np.nan, axis=0).ffill().fillna(0.0)


def run_etf_book(close: pd.DataFrame, rf: pd.Series, weights: pd.DataFrame, cost_bps: float = 5.0) -> PanelRun:
    cols = weights.columns
    r = close[cols].pct_change(fill_method=None).fillna(0.0)
    pos = weights.shift(1).fillna(0.0)
    gross = (pos * r.sub(rf, axis=0)).sum(axis=1)  # excess of T-bills
    delta = pos.diff().abs()
    delta.iloc[0] = pos.iloc[0].abs()
    turn = delta.sum(axis=1)
    cost = turn * cost_bps * BPS
    return PanelRun(net_ret=(gross - cost).rename("net_ret"), gross_ret=gross.rename("gross_ret"),
                    turnover=turn.rename("turnover"), weights=weights, gross_exposure=pos.abs().sum(axis=1))


def _vol(close, window=60):
    return close.pct_change(fill_method=None).rolling(window, min_periods=window // 2).std() * np.sqrt(TDAYS)


def _excess_momentum(close, rf, lb):
    """Total return over ``lb`` days minus the T-bill return over the same days."""
    rf_cum = np.log1p(rf).cumsum()
    return np.log(close / close.shift(lb)).sub(rf_cum - rf_cum.shift(lb), axis=0)


# --------------------------------------------------------------------------- E1
@dataclass(frozen=True)
class TsmomParams:
    lookbacks: tuple[int, ...] = (63, 126, 252)
    target_vol: float = 0.10
    vol_window: int = 60
    max_weight: float = 0.40
    max_gross: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def tsmom_weights(close, rf, assets, p: TsmomParams) -> pd.DataFrame:
    c = close[assets]
    votes = sum((_excess_momentum(c, rf, lb) > 0).astype(float) for lb in p.lookbacks) / len(p.lookbacks)
    ready = c.shift(max(p.lookbacks)).notna()
    strength = votes.where(ready, 0.0)
    vol = _vol(c, p.vol_window)
    raw = (strength / vol).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    shape = raw.div(raw.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
    r = c.pct_change(fill_method=None).fillna(0.0)
    # ex-ante book vol of today's shape on the trailing window
    bv = pd.Series(np.nan, index=c.index)
    w_np, r_np = shape.to_numpy(), r.to_numpy()
    for t in range(p.vol_window, len(c)):
        if w_np[t].any():
            bv.iloc[t] = (r_np[t - p.vol_window + 1:t + 1] @ w_np[t]).std(ddof=1) * np.sqrt(TDAYS)
    w = shape.mul((p.target_vol / bv).replace([np.inf, -np.inf], np.nan).fillna(0.0), axis=0)
    # conviction: average vote of the held names
    w = w.mul(strength.where(strength > 0).mean(axis=1).fillna(0.0), axis=0)
    w = w.clip(upper=p.max_weight)
    g = w.sum(axis=1)
    w = w.mul((p.max_gross / g).where(g > p.max_gross, 1.0), axis=0)
    return _monthly(w)


# --------------------------------------------------------------------------- E2
@dataclass(frozen=True)
class SectorParams:
    lookback: int = 252
    skip: int = 21
    top_k: int = 3

    def to_dict(self) -> dict:
        return asdict(self)


def sector_weights(close, rf, sectors, p: SectorParams) -> pd.DataFrame:
    c = close[sectors]
    score = _excess_momentum(c.shift(p.skip), rf.shift(p.skip), p.lookback - p.skip)
    rank = score.rank(axis=1, ascending=False)
    pick = (rank <= p.top_k) & (score > 0)  # absolute filter: unpicked slots stay in T-bills
    w = pick.astype(float) / p.top_k
    return _monthly(w)


# --------------------------------------------------------------------------- E3
@dataclass(frozen=True)
class RiskParityParams:
    vol_window: int = 60

    def to_dict(self) -> dict:
        return asdict(self)


def risk_parity_weights(close, rf, assets, p: RiskParityParams) -> pd.DataFrame:
    vol = _vol(close[assets], p.vol_window)
    inv = (1 / vol).replace([np.inf, -np.inf], np.nan)
    w = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
    return _monthly(w)


# --------------------------------------------------------------------------- benchmarks
def benchmark(close, rf, kind: str = "spy") -> pd.Series:
    if kind == "spy":
        w = pd.DataFrame({"SPY": 1.0}, index=close.index)
    elif kind == "60_40":
        w = _monthly(pd.DataFrame({"SPY": 0.6, "IEF": 0.4}, index=close.index))
    else:
        raise ValueError(kind)
    return run_etf_book(close, rf, w, cost_bps=0.0).net_ret
