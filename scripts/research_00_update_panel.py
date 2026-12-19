#!/usr/bin/env python3
"""Bring the daily spot panel (data/basket_momentum/ohlcv_1d.pkl) up to date.

    python scripts/research_00_update_panel.py            # incremental
    python scripts/research_00_update_panel.py --overlap 10

Re-fetches the last ``--overlap`` days for every coin already in the panel
(fresh bars overwrite cached ones, so a partial bar saved mid-day gets fixed),
fetches full history for USDT spot pairs listed since, and drops today's
unfinished bar. The old file is kept as ohlcv_1d.<last-date>.bak.pkl.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import ccxt
import pandas as pd

from trading.research.basket_momentum import fetch_daily_ohlcv, list_spot_usdt_symbols

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "basket_momentum" / "ohlcv_1d.pkl"


def update_panel(overlap: int = 5, start: str = "2021-01-01", backup: bool = True) -> pd.Timestamp:
    """Incremental update; returns the last complete bar."""
    args = argparse.Namespace(overlap=overlap, start=start)
    payload = pd.read_pickle(PANEL)
    closes, volume = payload["close"], payload["volume"]
    last = closes.index[-1]
    since = (last - pd.Timedelta(days=args.overlap)).strftime("%Y-%m-%d")
    today = pd.Timestamp.now(tz="UTC").floor("D")
    print(f"Panel {closes.shape[1]} coins, {closes.index[0].date()} → {last.date()}; refreshing from {since}")

    ex = ccxt.binance({"enableRateLimit": True})
    live = set(list_spot_usdt_symbols(ex))
    old = list(closes.columns)
    new = sorted(live - set(old))
    print(f"{len(old)} cached coins, {len(new)} newly listed")

    frames, failed = {}, []
    todo = [(s, since) for s in old] + [(s, args.start) for s in new]
    t0 = time.time()
    for i, (sym, start) in enumerate(todo, 1):
        try:
            frames[sym] = fetch_daily_ohlcv(ex, sym, start=start)
        except Exception as exc:  # noqa: BLE001  delisted coins: keep the cached history
            failed.append((sym, str(exc)[:60]))
        if i % 50 == 0:
            print(f"  {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)

    fresh_c = pd.concat({s: f["close"] for s, f in frames.items()}, axis=1)
    fresh_v = pd.concat({s: f["volume"] for s, f in frames.items()}, axis=1)
    # fresh data wins where both exist; then drop today's unfinished bar
    out_c = fresh_c.combine_first(closes).sort_index()
    out_v = fresh_v.combine_first(volume).reindex(out_c.index)
    out_c, out_v = out_c.loc[out_c.index < today], out_v.loc[out_c.index < today]
    out_c.columns = [str(c) for c in out_c.columns]
    out_v.columns = [str(c) for c in out_v.columns]

    # how much did the old last bar change? (it was saved mid-day)
    common = [c for c in old if c in fresh_c.columns]
    if last in fresh_c.index:
        chg = (fresh_c.loc[last, common] / closes.loc[last, common] - 1).abs()
        print(f"old last bar {last.date()}: median |close change| after refresh {chg.median():.2%}, "
              f"max {chg.max():.1%}")

    bak = PANEL.with_name(f"ohlcv_1d.{last.date()}.bak.pkl")
    if backup and not bak.exists():
        shutil.copy2(PANEL, bak)
    pd.to_pickle({"close": out_c, "volume": out_v}, PANEL)
    btc = out_c["BTC/USDT"].dropna()
    print(f"Saved {out_c.shape[1]} coins, {out_c.index[0].date()} → {out_c.index[-1].date()} "
          f"(BTC last close {btc.iloc[-1]:,.0f})" + (f"; backup {bak.name}" if backup else ""))
    print(f"{len(failed)} coins not served (delisted/halted), cached history kept"
          + (": " + ", ".join(s for s, _ in failed[:15]) + (" …" if len(failed) > 15 else "") if failed else ""))
    return out_c.index[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlap", type=int, default=5, help="days re-fetched before the last cached bar")
    ap.add_argument("--start", default="2021-01-01", help="history start for newly listed coins")
    args = ap.parse_args()
    update_panel(args.overlap, args.start)


if __name__ == "__main__":
    main()
