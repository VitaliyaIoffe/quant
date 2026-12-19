"""Crypto ideas on momentum, order flow, positioning and on-chain data (USDT-M perps).

J  Short-term cross-sectional momentum: long the top-N coins that rose most over k days,
   short those that fell most; dollar-neutral, gross 1, held k days.
K  Taker order flow: excess taker-buy share (k-day mean of taker-buy / quote volume, minus
   its 60-day mean). Long the most net-bought coins, short the most net-sold; held k days.
L  Positioning on BTC/ETH (Binance metrics, last 5-min sample of each UTC day):
   ``retail_fade``  short when the all-account long/short ratio is high vs its own history;
   ``top_follow``   follow the top traders' position long/short ratio.
   Signal = clip(±z / 2, -1, 1) with z the rolling z-score of log(ratio).
M  BTC on-chain (CoinMetrics), lagged one extra day because day D is published after D ends:
   ``netflow{k}``  k-day exchange net outflow / supply on exchanges, z-scored over 365 days
                   (coins leaving exchanges = accumulation = bullish);
   ``mvrv``        minus the 365-day z-score of MVRV (cheap vs realised price = bullish).

L and M size each asset to a target vol, gross <= 1, daily with a 5% buffer, 6 bps per side.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from trading.research.candidates import DAYS, PanelRun, _rebalance
from trading.research.perp_ls import _tradeable, run_perp_book


def _zscore(x: pd.DataFrame, window: int) -> pd.DataFrame:
    m = x.rolling(window, min_periods=window // 2).mean()
    s = x.rolling(window, min_periods=window // 2).std()
    return (x - m) / s.replace(0.0, np.nan)


def _quintile_book(score: pd.DataFrame, univ: pd.DataFrame, quantile: float, gross: float, hold: int):
    pct = score.where(univ).rank(axis=1, pct=True)
    longs = (pct > 1 - quantile).astype(float)
    shorts = (pct <= quantile).astype(float)
    nl = longs.sum(axis=1).replace(0, np.nan)
    ns = shorts.sum(axis=1).replace(0, np.nan)
    w = longs.div(nl, axis=0).fillna(0.0) * (gross / 2) - shorts.div(ns, axis=0).fillna(0.0) * (gross / 2)
    return _rebalance(w, hold)


def _sized(signal: pd.DataFrame, px: pd.DataFrame, target_vol: float, vol_window: int,
           max_gross: float, buffer: float) -> pd.DataFrame:
    vol = px.pct_change(fill_method=None).rolling(vol_window, min_periods=vol_window // 2).std() * np.sqrt(DAYS)
    w = (signal * (target_vol / vol) / signal.shape[1]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    g = w.abs().sum(axis=1)
    w = w.mul((max_gross / g).where(g > max_gross, 1.0), axis=0)
    return _rebalance(w, 1, buffer, max_gross)


# --------------------------------------------------------------------------- J
@dataclass(frozen=True)
class MomentumParams:
    lookback: int = 7
    universe_n: int = 30
    quantile: float = 0.2
    gross: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def run_st_momentum(spot_close, spot_volume, perp_close, funding, p: MomentumParams) -> PanelRun:
    univ, cost, px = _tradeable(spot_close, spot_volume, perp_close, funding, p.universe_n)
    w = _quintile_book(px.pct_change(p.lookback, fill_method=None), univ, p.quantile, p.gross, p.lookback)
    return run_perp_book(w, perp_close, funding, cost)


# --------------------------------------------------------------------------- K
@dataclass(frozen=True)
class FlowParams:
    lookback: int = 3
    base_window: int = 60
    universe_n: int = 30
    quantile: float = 0.2
    gross: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def run_taker_flow(spot_close, spot_volume, perp_close, funding, taker_buy, quote_vol, p: FlowParams) -> PanelRun:
    univ, cost, px = _tradeable(spot_close, spot_volume, perp_close, funding, p.universe_n)
    share = (taker_buy / quote_vol.replace(0.0, np.nan)).reindex(index=px.index, columns=px.columns)
    excess = share.rolling(p.lookback, min_periods=p.lookback).mean() \
        - share.rolling(p.base_window, min_periods=p.base_window // 2).mean()
    w = _quintile_book(excess, univ, p.quantile, p.gross, p.lookback)
    return run_perp_book(w, perp_close, funding, cost)


# --------------------------------------------------------------------------- L, M
@dataclass(frozen=True)
class SignalParams:
    kind: str = "retail_fade"       # retail_fade | top_follow | netflow7 | netflow30 | mvrv
    assets: tuple[str, ...] = ("BTC/USDT",)
    window: int = 90                # z-score window (L); M uses 365
    long_only: bool = False
    target_vol: float = 0.25
    vol_window: int = 30
    max_gross: float = 1.0
    buffer: float = 0.05
    cost_bps: float = 6.0

    def to_dict(self) -> dict:
        return asdict(self)


def raw_signal(data: dict[str, pd.DataFrame], p: SignalParams) -> pd.DataFrame:
    """Signal in [-1, 1] known at the close of each day."""
    a = list(p.assets)
    if p.kind == "retail_fade":
        s = (-_zscore(np.log(data["count_long_short_ratio"][a]), p.window) / 2).clip(-1, 1)
    elif p.kind == "top_follow":
        s = (_zscore(np.log(data["sum_toptrader_long_short_ratio"][a]), p.window) / 2).clip(-1, 1)
    elif p.kind.startswith("netflow"):
        k = int(p.kind[len("netflow"):])
        net = (data["FlowOutExNtv"][a] - data["FlowInExNtv"][a]).rolling(k, min_periods=k).sum()
        s = _zscore(net / data["SplyExNtv"][a], 365).clip(-1, 1).shift(1)  # published after D ends
    elif p.kind == "mvrv":
        s = (-_zscore(data["CapMVRVCur"][a], 365)).clip(-1, 1).shift(1)
    else:
        raise ValueError(p.kind)
    return s.clip(lower=0.0) if p.long_only else s


def run_signal_book(perp_close, funding, data, p: SignalParams) -> PanelRun:
    px = perp_close[list(p.assets)]
    sig = raw_signal(data, p).reindex(px.index).fillna(0.0)
    w = _sized(sig, px, p.target_vol, p.vol_window, p.max_gross, p.buffer)
    zero = pd.DataFrame(0.0, index=w.index, columns=w.columns)
    return run_perp_book(w, perp_close, funding, zero, perp_cost_floor_bps=p.cost_bps)
