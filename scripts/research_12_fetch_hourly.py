#!/usr/bin/env python3
"""Fetch Binance USDT-M BTC perp hourly bars and funding prints since 2021 (public data).

    python scripts/research_12_fetch_hourly.py

Writes data/intraday/btc_perp_1h.pkl: {"close": Series (hour-open UTC index), "funding": Series of prints}.
The last, still-forming hour is dropped.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trading.research.carry import _fetch_funding  # noqa: E402

OUT = ROOT / "data" / "intraday" / "btc_perp_1h.pkl"
SYMBOL = "BTC/USDT:USDT"


def main() -> None:
    import ccxt

    ex = ccxt.binanceusdm({"enableRateLimit": True})
    since = int(pd.Timestamp("2021-01-01", tz="UTC").timestamp() * 1000)
    rows, cursor = [], since
    while True:
        batch = ex.fetch_ohlcv(SYMBOL, "1h", since=cursor, limit=1000)
        if not batch:
            break
        rows += batch
        nxt = batch[-1][0] + 3_600_000
        if nxt <= cursor or len(batch) < 1000:
            break
        cursor = nxt
    close = pd.Series({pd.Timestamp(r[0], unit="ms", tz="UTC"): float(r[4]) for r in rows}).sort_index()
    close = close[~close.index.duplicated()]
    now = pd.Timestamp.now(tz="UTC").floor("h")
    close = close[close.index < now - pd.Timedelta(hours=1)]  # bar opened at now-1h may still be forming
    fund = _fetch_funding(ex, SYMBOL, since)
    pd.to_pickle({"close": close, "funding": fund}, OUT)
    print(f"{len(close)} hourly bars {close.index[0]} → {close.index[-1]}; {len(fund)} funding prints")


if __name__ == "__main__":
    main()
