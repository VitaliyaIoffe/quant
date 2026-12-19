"""Portfolio layer: combine strategy streams, hedge their beta, lever the result.

All streams are daily returns in excess of T-bills on a common (equity
trading-day) calendar. Every decision uses data up to the previous close and
is refreshed at month ends.

* ``equal_risk``: weight each sleeve by 1 / trailing realised vol, normalised.
  A sleeve joins once it has ``min_obs`` days of history.
* ``beta_hedge``: subtract beta_{t-1} x benchmark, beta from a trailing window,
  minus trading cost on hedge changes and an annual carry cost (borrow / funding).
* ``lever``: scale to a target vol, capped; pay ``spread`` above T-bills on
  the borrowed part (returns are already excess of T-bills).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading.research import BPS


def _month_end(index: pd.DatetimeIndex) -> pd.Series:
    per = index.year * 12 + index.month
    return pd.Series(np.r_[per[1:] != per[:-1], True], index=index)


def _hold_monthly(x: pd.DataFrame | pd.Series):
    """Decide at month ends with data to that close, hold from the next day."""
    m = _month_end(x.index).to_numpy()
    y = x.copy()
    y.iloc[~m] = np.nan
    return y.ffill().shift(1)


def to_trading_days(daily: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Compound a 7-day (crypto) return series onto a trading-day calendar:
    weekend returns land on the next trading day."""
    s = daily.dropna()
    if s.empty:
        return pd.Series(np.nan, index=index)
    bucket = index[np.searchsorted(index, s.index, side="left").clip(0, len(index) - 1)]
    out = np.log1p(s).groupby(bucket).sum()
    out = np.expm1(out).reindex(index)
    first = index[index >= s.index[0]][0]
    out.loc[out.index < first] = np.nan
    return out.where(out.index <= s.index[-1] + pd.Timedelta(days=4))


def equal_risk(streams: pd.DataFrame, window: int = 252, min_obs: int = 126, periods: int = 252,
               cost_bps: float = 5.0) -> tuple[pd.Series, pd.DataFrame]:
    vol = streams.rolling(window, min_periods=min_obs).std()
    inv = (1.0 / vol).where(vol > 0)
    w = inv.div(inv.sum(axis=1), axis=0)
    w = _hold_monthly(w).fillna(0.0)
    r = (w * streams.fillna(0.0)).sum(axis=1)
    cost = w.diff().abs().sum(axis=1).fillna(0.0) * cost_bps * BPS
    return (r - cost).rename("ensemble"), w


def beta_hedge(stream: pd.Series, bench: pd.Series, window: int = 252, min_obs: int = 126,
               cost_bps: float = 5.0, carry_annual: float = 0.0025, periods: int = 252,
               bench_carry: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
    """``bench_carry``: extra per-period cost of holding the short (e.g. perp
    funding paid by shorts when negative); if None, ``carry_annual`` is used."""
    both = pd.concat({"s": stream, "b": bench}, axis=1)
    cov = both["s"].rolling(window, min_periods=min_obs).cov(both["b"])
    var = both["b"].rolling(window, min_periods=min_obs).var()
    beta = _hold_monthly((cov / var).clip(-2, 2)).fillna(0.0)
    beta = beta.where(stream.notna(), 0.0)
    carry = bench_carry.reindex(stream.index).fillna(0.0) if bench_carry is not None else carry_annual / periods
    hedged = stream - beta * bench.fillna(0.0) - beta.abs() * carry - beta.diff().abs().fillna(0.0) * cost_bps * BPS
    return hedged.where(stream.notna()), beta


def lever(stream: pd.Series, target_vol: float = 0.10, max_lev: float = 3.0, window: int = 63,
          spread_annual: float = 0.01, periods: int = 252, cost_bps: float = 5.0) -> tuple[pd.Series, pd.Series]:
    vol = stream.rolling(window, min_periods=window // 2).std() * np.sqrt(periods)
    lev = _hold_monthly((target_vol / vol).clip(0, max_lev)).fillna(1.0)
    out = lev * stream - (lev - 1).clip(lower=0) * spread_annual / periods - lev.diff().abs().fillna(0.0) * cost_bps * BPS
    return out.rename("levered"), lev
