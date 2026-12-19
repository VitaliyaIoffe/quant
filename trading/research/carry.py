"""Funding-rate carry: long spot, short the USDT-margined perpetual.

When a perp's funding rate is positive, shorts are paid by longs. Holding
equal notional long spot and short perp is (nearly) price-neutral and earns
that funding. The risks are basis moves (spot vs perp diverging), funding
flipping negative, and the costs of four legs per round trip.

Return accounting for a pair weight ``w`` (fraction of capital in spot
notional, an equal perp short beside it):

    pnl_t = w_{t-1} * (spot_ret_t - perp_ret_t + funding_t)

``funding_t`` is the sum of funding prints in the bar (D 00:00, D+1 00:00],
which is the same window as the daily close-to-close return indexed D.
The perp leg needs margin, so returns are divided by ``capital_multiple``
(1.5 = spot fully paid + 50% of notional posted as perp margin).

Only positive funding can be harvested this way: the reverse trade needs a
spot short, which we don't assume.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from trading.research import BPS
from trading.research.candidates import PanelRun

DAYS = 365
# not crypto carry: stablecoins, gold, tokenised equities
NON_CRYPTO = {"BFUSD", "RLUSD", "USD1", "XAUT", "PAXG", "SKHYB", "SNDKB", "SOXLB", "SPCXB"}
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "carry" / "perp_panel.pkl"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _fetch_funding(ex, symbol: str, since_ms: int) -> pd.Series:
    rows, cursor = [], since_ms
    while True:
        batch = ex.fetch_funding_rate_history(symbol, since=cursor, limit=1000)
        if not batch:
            break
        rows += batch
        nxt = batch[-1]["timestamp"] + 1
        if nxt <= cursor or len(batch) < 1000:
            break
        cursor = nxt
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series({pd.Timestamp(r["timestamp"], unit="ms", tz="UTC"): float(r["fundingRate"]) for r in rows})
    return s[~s.index.duplicated()].sort_index()


def _fetch_daily(ex, symbol: str, since_ms: int) -> pd.Series:
    rows, cursor = [], since_ms
    while True:
        batch = ex.fetch_ohlcv(symbol, "1d", since=cursor, limit=1000)
        if not batch:
            break
        rows += batch
        nxt = batch[-1][0] + 86_400_000
        if nxt <= cursor or len(batch) < 1000:
            break
        cursor = nxt
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series({pd.Timestamp(r[0], unit="ms", tz="UTC"): float(r[4]) for r in rows})
    return s[~s.index.duplicated()].sort_index()


def daily_funding(prints: pd.Series) -> pd.Series:
    """Sum funding prints into the daily bar they belong to: a print at
    D+1 00:00 is paid for holding through bar D."""
    if prints.empty:
        return prints
    bucket = (prints.index - pd.Timedelta(milliseconds=1)).floor("D")
    return prints.groupby(bucket).sum()


def fetch_perp_panel(bases: list[str], *, start: str = "2021-01-01", cache: Path = CACHE,
                     refresh: bool = False) -> dict[str, pd.DataFrame]:
    """``{"perp_close": df, "funding": df}`` with columns like ``BTC/USDT``
    (spot naming, so they line up with the spot panel). Cached to ``cache``."""
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)
    import ccxt

    ex = ccxt.binanceusdm({"enableRateLimit": True})
    markets = ex.load_markets()
    since = ex.parse8601(f"{start}T00:00:00Z")
    closes, funding = {}, {}
    for i, base in enumerate(bases, 1):
        # meme coins trade as 1000x contracts on Binance (1000SHIB, 1000PEPE, ...);
        # returns and funding rates are unaffected by the multiplier
        sym = next((f"{pre}{base}/USDT:USDT" for pre in ("", "1000", "1000000", "1M")
                    if f"{pre}{base}/USDT:USDT" in markets), None)
        if sym is None:
            continue
        for attempt in range(3):
            try:
                c = _fetch_daily(ex, sym, since)
                f = daily_funding(_fetch_funding(ex, sym, since))
                break
            except Exception as exc:  # noqa: BLE001 - network hiccups; retry then skip
                if attempt == 2:
                    print(f"[{i}/{len(bases)}] {sym}: skip ({exc})", flush=True)
                    c = f = pd.Series(dtype=float)
                time.sleep(2)
        if len(c) and len(f):
            closes[f"{base}/USDT"], funding[f"{base}/USDT"] = c, f
            print(f"[{i}/{len(bases)}] {sym}: {len(c)} days, {len(f)} funding days", flush=True)
    payload = {"perp_close": pd.DataFrame(closes).sort_index(), "funding": pd.DataFrame(funding).sort_index()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(payload, cache)
    return payload


def update_perp_panel(cache: Path = CACHE, overlap_days: int = 5) -> pd.Timestamp:
    """Incremental refresh of the cached perp panel: re-fetch the last
    ``overlap_days`` for every cached coin; fresh data wins. Drops today's
    unfinished bar and the partial first funding bucket of the window.
    Returns the last complete bar. New listings need a full ``--refresh``."""
    import ccxt

    payload = pd.read_pickle(cache)
    pc, fu = payload["perp_close"], payload["funding"]
    today = pd.Timestamp.now(tz="UTC").floor("D")
    pc, fu = pc.loc[pc.index < today], fu.loc[fu.index < today]
    start = min(pc.index[-1], fu.index[-1]) - pd.Timedelta(days=overlap_days)
    since = int(start.timestamp() * 1000)
    ex = ccxt.binanceusdm({"enableRateLimit": True})
    markets = ex.load_markets()
    new_c, new_f = {}, {}
    for col in pc.columns:
        base = col.split("/")[0]
        sym = next((f"{pre}{base}/USDT:USDT" for pre in ("", "1000", "1000000", "1M")
                    if f"{pre}{base}/USDT:USDT" in markets), None)
        if sym is None:
            continue  # delisted: keep history
        try:
            c = _fetch_daily(ex, sym, since)
            f = daily_funding(_fetch_funding(ex, sym, since))
        except Exception:  # noqa: BLE001
            continue
        if len(f):
            f = f.iloc[1:]  # first bucket only has the prints after ``since``
        new_c[col], new_f[col] = c, f
    out_c = pd.DataFrame(new_c).combine_first(pc).sort_index()
    out_f = pd.DataFrame(new_f).combine_first(fu).sort_index()
    out_c, out_f = out_c.loc[out_c.index < today], out_f.loc[out_f.index < today]
    pd.to_pickle({"perp_close": out_c, "funding": out_f}, cache)
    return min(out_c.index[-1], out_f.index[-1])


# ---------------------------------------------------------------------------
# Strategy
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CarryParams:
    lookback_days: int = 7  # trailing window for the funding signal
    enter_apr: float = 0.10  # enter when trailing funding annualised > this
    exit_apr: float = 0.05  # leave when it falls below this (hysteresis)
    max_names: int = 10
    weight_per_name: float = 0.10  # fixed slot size, so names entering/leaving don't churn the others
    universe_n: int = 30
    capital_multiple: float = 1.5
    perp_cost_floor_bps: float = 6.0
    # maker execution: fixed per-side costs replace the ADV model when set
    spot_cost_fixed_bps: float | None = None
    perp_cost_fixed_bps: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def carry_weights(funding: pd.DataFrame, eligible: pd.DataFrame, p: CarryParams) -> pd.DataFrame:
    """Pair weights decided at the close of each day from trailing funding."""
    apr = funding.rolling(p.lookback_days, min_periods=p.lookback_days).mean() * DAYS
    apr = apr.where(eligible.reindex_like(apr).fillna(False).astype(bool))
    vals = apr.to_numpy()
    held = np.zeros(vals.shape[1], dtype=bool)
    out = np.zeros(vals.shape)
    for t in range(len(vals)):
        row = vals[t]
        ok = np.isfinite(row)
        # leave: below exit threshold or no longer eligible
        held &= ok & (np.nan_to_num(row, nan=-np.inf) >= p.exit_apr)
        # enter: best candidates above the entry threshold, while slots are free
        free = p.max_names - held.sum()
        if free > 0:
            cand = np.where(ok & ~held & (np.nan_to_num(row, nan=-np.inf) > p.enter_apr))[0]
            if len(cand):
                best = cand[np.argsort(-row[cand])][:free]
                held[best] = True
        out[t] = held * p.weight_per_name
    return pd.DataFrame(out, index=apr.index, columns=apr.columns)


def run_carry(
    spot_close: pd.DataFrame,
    perp_close: pd.DataFrame,
    funding: pd.DataFrame,
    spot_cost_bps: pd.DataFrame,
    eligible: pd.DataFrame,
    p: CarryParams,
) -> PanelRun:
    cols = [c for c in perp_close.columns if c in spot_close.columns and c in funding.columns]
    idx = spot_close.index
    spot = spot_close[cols]
    perp = perp_close[cols].reindex(idx)
    fund = funding[cols].reindex(idx)
    # need both legs priced and funding known to hold the pair
    priced = spot.notna() & perp.notna() & fund.notna()
    w = carry_weights(fund, eligible.reindex(index=idx, columns=cols).fillna(False) & priced, p)

    pos = w.shift(1).fillna(0.0)
    spot_ret = spot.pct_change(fill_method=None)
    perp_ret = perp.pct_change(fill_method=None)
    leg = (spot_ret - perp_ret).fillna(0.0) + fund.fillna(0.0)
    gross = pos.mul(leg).sum(axis=1)

    delta = pos.diff().abs()
    delta.iloc[0] = pos.iloc[0].abs()
    s_cost = spot_cost_bps[cols].reindex(idx).ffill().fillna(spot_cost_bps.max().max())
    p_cost = np.maximum(p.perp_cost_floor_bps, 0.5 * s_cost)
    if p.spot_cost_fixed_bps is not None:
        s_cost = s_cost * 0.0 + p.spot_cost_fixed_bps
    if p.perp_cost_fixed_bps is not None:
        p_cost = p_cost * 0.0 + p.perp_cost_fixed_bps
    cost = delta.mul((s_cost + p_cost) * BPS).sum(axis=1)
    k = p.capital_multiple
    return PanelRun(
        net_ret=((gross - cost) / k).rename("net_ret"),
        gross_ret=(gross / k).rename("gross_ret"),
        turnover=(delta.sum(axis=1) * 2 / k).rename("turnover"),  # both legs, per unit capital
        weights=w,
        gross_exposure=pos.sum(axis=1) * 2 / k,
    )
