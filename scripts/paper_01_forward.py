#!/usr/bin/env python3
"""Forward paper test (shadow book) of the frozen crypto strategies.

    python scripts/paper_01_forward.py            # update data, record new decisions, score the ledger
    python scripts/paper_01_forward.py --no-fetch # score only, using cached data

Each run records target weights for every new complete daily bar into an
append-only ledger (data/paper/decisions.csv), stamped with the wall-clock
time they were written. PnL is then scored from the ledger against prices
that arrive later. A decision written more than 36h after its bar closed is
flagged ``backfilled`` (computed from frozen rules, but not recorded ahead).

Frozen 2026-12-11, before the first paper decision. Do not edit: change
means a new paper strategy with a new name.
  trend   TrendParams(lookbacks=(20,60,120), target_vol=0.2, universe_n=10)
          (the config walk-forward picked for the latest fold); spot, long/flat;
          costs: spot ADV model.
  carry   CarryParams(lookback 30d, enter 5% APR, exit 2.5%), maker costs
          (spot 10 bps, perp 4 bps); ON only while the median trailing-30d
          funding APR across the PIT top-30 (with perps) is >= 10%.
  blend   50% trend + 50% carry sleeves (carry sleeve sits in cash when off).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from trading.research import BPS  # noqa: E402
from trading.research.candidates import DAYS, TrendParams, trend_weights, universe_and_costs  # noqa: E402
from trading.research.carry import CACHE, CarryParams, carry_weights, update_perp_panel  # noqa: E402
from trading.research.metrics import sharpe  # noqa: E402
from trading.research.rebalancing import perp_universe  # noqa: E402

PANEL = ROOT / "data" / "basket_momentum" / "ohlcv_1d.pkl"
OUT = ROOT / "data" / "paper"
LEDGER = OUT / "decisions.csv"
START = pd.Timestamp("2026-12-06", tz="UTC")  # first bar decided after the freeze

TREND = TrendParams(lookbacks=(20, 60, 120), target_vol=0.2, universe_n=10)
CARRY = CarryParams(lookback_days=30, enter_apr=0.05, exit_apr=0.025, spot_cost_fixed_bps=10.0, perp_cost_fixed_bps=4.0)
GATE_APR = 0.10
SLEEVES = {"trend": 0.5, "carry": 0.5}


# --------------------------------------------------------------------------- decisions
def trend_targets(closes, volume) -> pd.DataFrame:
    univ, _ = universe_and_costs(closes, volume, universe_n=TREND.universe_n)
    return trend_weights(closes, univ, TREND)


def carry_gate(closes, volume, pc, fu) -> pd.Series:
    univ, _, cols = perp_universe(closes, volume, pc, fu, CARRY.universe_n)
    apr = fu[cols].reindex(closes.index).rolling(30, min_periods=30).mean() * DAYS
    return apr.where(univ).median(axis=1) >= GATE_APR


def carry_targets(closes, volume, pc, fu) -> pd.DataFrame:
    """Pair weight per coin (long spot + short perp of the same size), gated."""
    univ, _ = universe_and_costs(closes, volume, universe_n=CARRY.universe_n)
    cols = [c for c in pc.columns if c in closes.columns and c in fu.columns]
    idx = closes.index
    priced = closes[cols].notna() & pc[cols].reindex(idx).notna() & fu[cols].reindex(idx).notna()
    w = carry_weights(fu[cols].reindex(idx), univ.reindex(columns=cols).fillna(False) & priced, CARRY)
    gate = carry_gate(closes, volume, pc, fu)
    return w.mul(gate.astype(float), axis=0)


def record(closes, volume, pc, fu, last_bar) -> int:
    now = pd.Timestamp.now(tz="UTC")
    done = set()
    if LEDGER.exists():
        led = pd.read_csv(LEDGER, parse_dates=["date"])
        done = set(led["date"].dt.tz_convert("UTC") if led["date"].dt.tz is not None else led["date"].dt.tz_localize("UTC"))
    tw = trend_targets(closes, volume)
    cw = carry_targets(closes, volume, pc, fu)
    gate = carry_gate(closes, volume, pc, fu)
    days = [d for d in closes.index if START <= d <= last_bar and d not in done]
    rows = []
    for d in days:
        backfilled = now - (d + pd.Timedelta(days=1)) > pd.Timedelta(hours=36)
        for strat, w in (("trend", tw), ("carry", cw)):
            row = w.loc[d]
            for sym, wt in row[row != 0].items():
                rows.append({"date": d, "strategy": strat, "symbol": sym, "weight": float(wt),
                             "recorded_at": now.isoformat(timespec="seconds"), "backfilled": backfilled})
        rows.append({"date": d, "strategy": "carry_gate", "symbol": "", "weight": float(gate.loc[d]),
                     "recorded_at": now.isoformat(timespec="seconds"), "backfilled": backfilled})
    if rows:
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(LEDGER, mode="a", header=not LEDGER.exists(), index=False)
    return len(days)


# --------------------------------------------------------------------------- scoring
def _ledger_weights(led: pd.DataFrame, strategy: str, index, columns) -> pd.DataFrame:
    sub = led[led["strategy"] == strategy]
    w = sub.pivot_table(index="date", columns="symbol", values="weight", aggfunc="sum")
    days = sorted(led["date"].unique())
    return w.reindex(index=pd.DatetimeIndex(days)).reindex(columns=columns).fillna(0.0).reindex(index)


def score(closes, volume, pc, fu) -> pd.DataFrame:
    led = pd.read_csv(LEDGER)
    led["date"] = pd.to_datetime(led["date"], utc=True)
    days = pd.DatetimeIndex(sorted(led["date"].unique()))
    # a decision at close d earns d -> d+1; the last decision has no outcome yet
    idx = closes.index[(closes.index >= days[0])]
    _, spot_cost = universe_and_costs(closes, volume, universe_n=TREND.universe_n)

    # trend: spot long/flat
    tw = _ledger_weights(led, "trend", idx, closes.columns).ffill()
    tw = tw.loc[tw.index <= days[-1]].reindex(idx).ffill()
    pos = tw.shift(1).fillna(0.0)
    r = closes.reindex(idx).pct_change(fill_method=None).fillna(0.0)
    cost = pos.diff().abs().fillna(pos.abs()).mul(spot_cost.reindex(idx).ffill().fillna(200.0) * BPS).sum(axis=1)
    trend = (pos * r).sum(axis=1) - cost

    # carry: pair = long spot + short perp, per 1.5 units of capital
    cols = [c for c in pc.columns if c in closes.columns]
    cw = _ledger_weights(led, "carry", idx, cols)
    cw = cw.loc[cw.index <= days[-1]].reindex(idx).ffill()
    cpos = cw.shift(1).fillna(0.0)
    leg = (closes[cols].reindex(idx).pct_change(fill_method=None) - pc[cols].reindex(idx).pct_change(fill_method=None)).fillna(0.0) \
        + fu[cols].reindex(idx).fillna(0.0)
    ccost = cpos.diff().abs().fillna(cpos.abs()).sum(axis=1) * (CARRY.spot_cost_fixed_bps + CARRY.perp_cost_fixed_bps) * BPS
    carry = ((cpos * leg).sum(axis=1) - ccost) / CARRY.capital_multiple

    out = pd.DataFrame({"trend": trend, "carry": carry})
    out["blend"] = SLEEVES["trend"] * out["trend"] + SLEEVES["carry"] * out["carry"]
    out["btc"] = closes["BTC/USDT"].reindex(idx).pct_change(fill_method=None).fillna(0.0)
    out = out.iloc[1:]  # first row: positions not yet held
    out = out.loc[out.index <= days[-1] + pd.Timedelta(days=1)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    if not args.no_fetch:
        from research_00_update_panel import update_panel
        last_spot = update_panel(backup=False)
        last_perp = update_perp_panel()
        print(f"data: spot through {last_spot.date()}, perps through {last_perp.date()}")
    d = pd.read_pickle(PANEL)
    closes, volume = d["close"], d["volume"]
    perp = pd.read_pickle(CACHE)
    pc, fu = perp["perp_close"], perp["funding"]
    last_bar = min(closes.index[-1], pc.index[-1], fu.index[-1])
    closes, volume = closes.loc[:last_bar], volume.loc[:last_bar]

    n = record(closes, volume, pc, fu, last_bar)
    print(f"recorded decisions for {n} new day(s), through {last_bar.date()}")
    led = pd.read_csv(LEDGER)
    pnl = score(closes, volume, pc, fu)
    pnl.to_csv(OUT / "pnl.csv")
    if pnl.empty:
        print("no scored days yet: the first decision earns from the next bar")
        return
    eq = (1 + pnl).cumprod()
    print(f"\nPaper since {pnl.index[0].date()} ({len(pnl)} days scored; "
          f"{int(led['backfilled'].astype(str).eq('True').sum())} backfilled ledger rows):")
    for c in pnl.columns:
        s = sharpe(pnl[c], DAYS) if len(pnl) > 5 else float("nan")
        dd = (eq[c] / eq[c].cummax() - 1).min()
        print(f"  {c:<6} return {eq[c].iloc[-1] - 1:+.2%} | maxDD {dd:.2%} | Sharpe {s:.2f}")
    gate = led[led["strategy"] == "carry_gate"].iloc[-1]
    print(f"  carry gate on latest bar: {'ON' if float(gate['weight']) > 0 else 'OFF'} "
          f"(median top-30 trailing funding must be >= {GATE_APR:.0%} APR)")
    held = led[(led["strategy"] == "trend") & (led["date"] == led["date"].max())]
    print(f"  trend holdings on latest bar: " + (", ".join(f"{r.symbol} {r.weight:.1%}" for r in held.itertuples()) or "all cash"))


if __name__ == "__main__":
    main()
