#!/usr/bin/env python3
"""Forward paper test (shadow book) of equity strategy E2, sector momentum.

    python scripts/paper_02_equities.py            # refresh ETF data, record new decisions, score
    python scripts/paper_02_equities.py --no-fetch

Frozen 2026-12-11 (passed dev gates; blind holdout Sharpe 0.60 vs SPY 0.08):
  SectorParams(lookback=252, skip=21, top_k=3), 9 SPDR sectors, absolute filter
  vs T-bills, decided at month-end closes, 5 bps per side, excess of T-bills.
Ledger: data/paper/equities_decisions.csv (append-only, stamped with recorded_at).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trading.research.equities import TDAYS, SectorParams, load_etfs, run_etf_book, sector_weights
from trading.research.metrics import sharpe

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "equities" / "etf_daily.pkl"
OUT = ROOT / "data" / "paper"
LEDGER = OUT / "equities_decisions.csv"
START = pd.Timestamp("2026-12-10", tz="UTC")  # latest close when the rules were frozen
PARAMS = SectorParams(lookback=252, skip=21, top_k=3)


def refresh() -> None:
    import yfinance as yf

    d = pd.read_pickle(DATA)
    tick = list(d["close"].columns)
    df = yf.download(tick, start="2003-01-01", auto_adjust=True, progress=False, threads=True)
    close, vol = df["Close"], df["Volume"]
    close.index = pd.to_datetime(close.index).tz_localize("UTC")
    vol.index = close.index
    # drop today's bar while the US session is still open (closes 21:00 UTC)
    now = pd.Timestamp.now(tz="UTC")
    if close.index[-1].normalize() == now.normalize() and now.hour < 21:
        close, vol = close.iloc[:-1], vol.iloc[:-1]
    pd.to_pickle({**d, "close": close, "volume": vol}, DATA)
    print(f"ETF data through {close.index[-1].date()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    if not args.no_fetch:
        refresh()
    close, rf, _, sectors = load_etfs(str(DATA))
    w = sector_weights(close, rf, sectors, PARAMS)
    now = pd.Timestamp.now(tz="UTC")
    done = set()
    if LEDGER.exists():
        done = set(pd.to_datetime(pd.read_csv(LEDGER)["date"], utc=True))
    rows = []
    for d in [d for d in close.index if d >= START and d not in done]:
        backfilled = now - (d + pd.Timedelta(days=1)) > pd.Timedelta(hours=36)
        held = w.loc[d][w.loc[d] > 0]
        for sym, wt in (held.items() if len(held) else [("CASH", 0.0)]):
            rows.append({"date": d, "symbol": sym, "weight": float(wt),
                         "recorded_at": now.isoformat(timespec="seconds"), "backfilled": backfilled})
    if rows:
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(LEDGER, mode="a", header=not LEDGER.exists(), index=False)
    print(f"recorded {len({r['date'] for r in rows})} new trading day(s)")
    if not LEDGER.exists():
        return

    led = pd.read_csv(LEDGER)
    led["date"] = pd.to_datetime(led["date"], utc=True)
    lw = led[led["symbol"] != "CASH"].pivot_table(index="date", columns="symbol", values="weight", aggfunc="sum")
    days = pd.DatetimeIndex(sorted(led["date"].unique()))
    lw = lw.reindex(index=days, columns=sectors).fillna(0.0)
    idx = close.index[close.index >= days[0]]
    lw = lw.reindex(idx).ffill()
    net = run_etf_book(close.loc[idx], rf.loc[idx], lw).net_ret.iloc[1:]
    spy = close["SPY"].loc[idx].pct_change().sub(rf.loc[idx]).iloc[1:]
    pnl = pd.DataFrame({"E2": net, "SPY": spy})
    pnl.to_csv(OUT / "equities_pnl.csv")
    latest = led[led["date"] == led["date"].max()]
    print(f"holdings decided {latest['date'].iloc[0].date()}: "
          + ", ".join(f"{r.symbol} {r.weight:.0%}" for r in latest.itertuples()))
    if len(pnl):
        eq = (1 + pnl).cumprod()
        for c in pnl:
            s = sharpe(pnl[c], TDAYS) if len(pnl) > 5 else float("nan")
            print(f"  {c:<4} excess {eq[c].iloc[-1] - 1:+.2%} | maxDD {(eq[c] / eq[c].cummax() - 1).min():.2%} | "
                  f"Sharpe {s:.2f} ({len(pnl)} days)")
    else:
        print("no scored days yet")


if __name__ == "__main__":
    main()
