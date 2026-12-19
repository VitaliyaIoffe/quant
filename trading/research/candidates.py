"""Vectorised multi-coin strategy candidates on a daily close/volume panel.

Each ``*_weights`` function returns target weights decided at the close of
day t (index t). :func:`run_weights` applies them from day t+1, charges
ADV-scaled costs on every change, and returns net/gross/turnover series that
:meth:`trading.research.journal.Journal.log_run` accepts directly.

Long/flat candidates can trade on spot (TWSQ / Kraken). Long/short ones need
perpetuals and are research-only until a venue for shorts is chosen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from trading.research import BPS
from trading.research.basket_momentum import (
    cost_bps_from_adv,
    is_crypto_base,
    dollar_volume,
    point_in_time_universe,
    trailing_adv,
)

DAYS = 365
MAJORS = ("BTC/USDT", "ETH/USDT")


@dataclass
class PanelRun:
    net_ret: pd.Series
    gross_ret: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame
    gross_exposure: pd.Series


def universe_and_costs(
    closes: pd.DataFrame, volume: pd.DataFrame, *, universe_n: int = 20, min_adv_usd: float = 1e6
) -> tuple[pd.DataFrame, pd.DataFrame]:
    adv = trailing_adv(dollar_volume(closes, volume))
    # stablecoins / wrappers can sit in the raw panel; never let them into a universe
    drop = [c for c in adv.columns if not is_crypto_base(str(c).split("/")[0])]
    if drop:
        adv = adv.copy()
        adv[drop] = np.nan
    universe = point_in_time_universe(adv, universe_n=universe_n, min_adv_usd=min_adv_usd)
    return universe, cost_bps_from_adv(adv, universe)


def _rebalance(weights: pd.DataFrame, every: int, buffer: float = 0.0, max_gross: float | None = None) -> pd.DataFrame:
    """Only trade every ``every`` days, and skip changes smaller than ``buffer``."""
    on = np.arange(len(weights)) % int(every) == 0
    stepped = weights.where(pd.Series(on, index=weights.index), np.nan, axis=0).ffill().fillna(0.0)
    if buffer <= 0:
        return stepped
    out = stepped.copy()
    prev = np.zeros(stepped.shape[1])
    vals = stepped.to_numpy()
    res = np.empty_like(vals)
    for i in range(len(vals)):
        tgt = vals[i]
        move = np.abs(tgt - prev) >= buffer
        # always allow fully closing a position
        move |= (tgt == 0) & (prev != 0)
        prev = np.where(move, tgt, prev)
        # stale (un-traded) weights can push the book over its gross cap
        g = np.abs(prev).sum()
        if max_gross is not None and g > max_gross:
            prev = prev * (max_gross / g)
        res[i] = prev
    out.loc[:, :] = res
    return out


def run_weights(closes: pd.DataFrame, weights: pd.DataFrame, cost_bps: pd.DataFrame) -> PanelRun:
    asset_ret = closes.pct_change(fill_method=None).fillna(0.0)
    pos = weights.reindex_like(closes).fillna(0.0).shift(1).fillna(0.0)
    gross = pos.mul(asset_ret).sum(axis=1)
    delta = pos.diff().abs()
    delta.iloc[0] = pos.iloc[0].abs()
    # a coin can leave the PIT universe while held: charge the max cost then
    cost_rate = cost_bps.reindex_like(closes).ffill().fillna(cost_bps.max().max()) * BPS
    cost = delta.mul(cost_rate).sum(axis=1)
    return PanelRun(
        net_ret=(gross - cost).rename("net_ret"),
        gross_ret=gross.rename("gross_ret"),
        turnover=delta.sum(axis=1).rename("turnover"),
        weights=weights,
        gross_exposure=pos.abs().sum(axis=1),
    )


# ---------------------------------------------------------------------------
# Candidate 1: multi-horizon time-series trend, inverse-vol, vol-targeted
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrendParams:
    lookbacks: tuple[int, ...] = (20, 60, 120)
    vol_window: int = 30
    target_vol: float = 0.30  # annualised, whole portfolio (approximate)
    max_gross: float = 1.0  # spot, no leverage
    max_weight: float = 0.35
    rebal_days: int = 7
    buffer: float = 0.02
    universe_n: int = 20
    # "portfolio": scale the whole book so its trailing realised vol hits
    # target_vol (accounts for correlation). "naive": per-name budget only.
    vol_method: str = "portfolio"
    port_vol_window: int = 60
    # hold coins other than BTC/ETH only while BTC's own trend vote is >= 0.5
    btc_regime: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _book_vol(weights: pd.DataFrame, rets: pd.DataFrame, window: int) -> pd.Series:
    """Ex-ante vol of today's weights, measured on the trailing ``window``
    days of returns (uses only data up to and including day t)."""
    w = weights.to_numpy()
    r = rets.fillna(0.0).to_numpy()
    out = np.full(len(w), np.nan)
    for t in range(window, len(w)):
        if not w[t].any():
            out[t] = 0.0
            continue
        cols = w[t] != 0
        pr = r[t - window + 1 : t + 1][:, cols] @ w[t, cols]
        out[t] = pr.std(ddof=1) * np.sqrt(DAYS)
    return pd.Series(out, index=weights.index)


def trend_weights(closes: pd.DataFrame, universe: pd.DataFrame, p: TrendParams) -> pd.DataFrame:
    rets = closes.pct_change(fill_method=None)
    # signal in [0, 1]: share of lookbacks with a positive return
    votes = sum((closes.pct_change(lb, fill_method=None) > 0).astype(float) for lb in p.lookbacks)
    strength = (votes / len(p.lookbacks)).where(universe & closes.notna(), 0.0)
    if p.btc_regime:
        btc = closes["BTC/USDT"]
        btc_vote = sum((btc.pct_change(lb, fill_method=None) > 0).astype(float) for lb in p.lookbacks) / len(p.lookbacks)
        alts = [c for c in strength.columns if c not in MAJORS]
        strength[alts] = strength[alts].mul((btc_vote >= 0.5).astype(float), axis=0)
    vol = rets.rolling(p.vol_window, min_periods=p.vol_window // 2).std() * np.sqrt(DAYS)
    inv = (1.0 / vol).replace([np.inf, -np.inf], np.nan)
    raw = (strength * inv).fillna(0.0)
    if p.vol_method == "naive":
        # each name gets target_vol / sqrt(n): assumes zero correlation, so
        # realised vol overshoots badly in crypto
        n_univ = universe.sum(axis=1).clip(lower=1)
        w = raw.mul(p.target_vol / np.sqrt(n_univ), axis=0)
    elif p.vol_method == "portfolio":
        shape = raw.div(raw.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
        bv = _book_vol(shape, rets, p.port_vol_window)
        w = shape.mul((p.target_vol / bv).replace([np.inf, -np.inf], np.nan).fillna(0.0), axis=0)
        # keep conviction: weak trend votes should mean smaller total exposure
        w = w.mul(strength.where(strength > 0).mean(axis=1).fillna(0.0), axis=0)
    else:
        raise ValueError(p.vol_method)
    w = w.clip(upper=p.max_weight)
    gross = w.sum(axis=1)
    scale = (p.max_gross / gross).where(gross > p.max_gross, 1.0)
    w = w.mul(scale, axis=0)
    return _rebalance(w, p.rebal_days, p.buffer, p.max_gross)


# ---------------------------------------------------------------------------
# Candidate 2: cross-sectional momentum, market neutral (needs perps)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class XsParams:
    lookback: int = 30
    skip: int = 3  # skip the most recent days (short-term reversal)
    quantile: float = 0.3
    rebal_days: int = 7
    gross: float = 1.0
    universe_n: int = 30
    reverse: bool = False  # True = cross-sectional reversal

    def to_dict(self) -> dict:
        return asdict(self)


def xs_weights(closes: pd.DataFrame, universe: pd.DataFrame, p: XsParams) -> pd.DataFrame:
    mom = closes.shift(p.skip).pct_change(p.lookback, fill_method=None).where(universe)
    if p.reverse:
        mom = -mom
    pct = mom.rank(axis=1, pct=True)
    longs = (pct >= 1 - p.quantile).astype(float)
    shorts = (pct <= p.quantile).astype(float)
    nl = longs.sum(axis=1).replace(0, np.nan)
    ns = shorts.sum(axis=1).replace(0, np.nan)
    w = longs.div(nl, axis=0).fillna(0.0) * (p.gross / 2) - shorts.div(ns, axis=0).fillna(0.0) * (p.gross / 2)
    return _rebalance(w, p.rebal_days)


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
def btc_buy_hold(closes: pd.DataFrame, symbol: str = "BTC/USDT") -> pd.Series:
    return closes[symbol].pct_change(fill_method=None).fillna(0.0).rename("btc_bh")


def split_dev_holdout(series_or_frame, holdout_start: str):
    ts = pd.Timestamp(holdout_start, tz="UTC")
    idx = series_or_frame.index
    return series_or_frame.loc[idx < ts], series_or_frame.loc[idx >= ts]
