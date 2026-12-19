#!/usr/bin/env python3
"""Fetch positioning / order-flow / on-chain data since 2021 (all public, no keys).

    python scripts/research_13_fetch_flow.py [taker|metrics|onchain|all]

taker    Binance USDT-M daily klines for every perp in the perp panel: quote volume and taker-buy
         quote volume -> data/flow/taker.pkl {"quote_vol": df, "taker_buy": df}
metrics  data.binance.vision daily "metrics" files for BTCUSDT and ETHUSDT (5-min samples of open
         interest, top-trader and all-account long/short ratios, taker long/short volume ratio);
         the last sample of each UTC day is kept -> data/flow/metrics.pkl {column: df}
onchain  CoinMetrics community API, BTC and ETH: exchange inflow/outflow (native units), supply on
         exchanges, MVRV -> data/flow/onchain.pkl {metric: df}. Value for day D is published after
         D ends (~01:30 UTC next day), so strategies must lag it one extra day.
Days that are not complete yet (today) are dropped.
"""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from trading.research.carry import CACHE  # noqa: E402

OUT = ROOT / "data" / "flow"
START = "2021-01-01"
TODAY = pd.Timestamp.now(tz="UTC").floor("D")


def _get(url: str, tries: int = 3) -> bytes | None:
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(1 + k)
        except Exception:  # noqa: BLE001 - network hiccup, retry
            time.sleep(1 + k)
    return None


def fetch_taker() -> None:
    import ccxt

    ex = ccxt.binanceusdm({"enableRateLimit": True})
    markets = ex.load_markets()
    cols = list(pd.read_pickle(CACHE)["perp_close"].columns)
    since0 = int(pd.Timestamp(START, tz="UTC").timestamp() * 1000)
    qv, tb = {}, {}
    for i, c in enumerate(cols, 1):
        base = c.split("/")[0]
        sym = next((f"{pre}{base}/USDT:USDT" for pre in ("", "1000", "1000000", "1M")
                    if f"{pre}{base}/USDT:USDT" in markets), None)
        if sym is None:
            continue
        mid, rows, cursor = markets[sym]["id"], [], since0
        while True:
            try:
                b = ex.fapiPublicGetKlines({"symbol": mid, "interval": "1d", "startTime": cursor, "limit": 1500})
            except Exception as exc:  # noqa: BLE001
                print(f"{sym}: {exc}")
                break
            if not b:
                break
            rows += b
            if len(b) < 1500:
                break
            cursor = int(b[-1][0]) + 86_400_000
        if not rows:
            continue
        idx = pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True)
        qv[c] = pd.Series([float(r[7]) for r in rows], index=idx)
        tb[c] = pd.Series([float(r[10]) for r in rows], index=idx)
        if i % 25 == 0:
            print(f"  taker {i}/{len(cols)}", flush=True)
    q, t = pd.DataFrame(qv).sort_index(), pd.DataFrame(tb).sort_index()
    q, t = q[q.index < TODAY], t[t.index < TODAY]
    pd.to_pickle({"quote_vol": q, "taker_buy": t}, OUT / "taker.pkl")
    print(f"taker: {q.shape[1]} perps, {q.index[0].date()} → {q.index[-1].date()}")


def fetch_metrics(symbols=("BTCUSDT", "ETHUSDT")) -> None:
    days = pd.date_range(pd.Timestamp(START, tz="UTC"), TODAY - pd.Timedelta(days=1), freq="D")
    url = "https://data.binance.vision/data/futures/um/daily/metrics/{s}/{s}-metrics-{d}.zip"

    def one(arg):
        s, d = arg
        raw = _get(url.format(s=s, d=d.strftime("%Y-%m-%d")))
        if raw is None:
            return s, d, None
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(z.open(z.namelist()[0]))
        if df.empty:
            return s, d, None
        df = df.sort_values("create_time")
        return s, d, df.drop(columns=["create_time", "symbol"]).iloc[-1]

    jobs = [(s, d) for s in symbols for d in days]
    out: dict[str, dict] = {}
    with ThreadPoolExecutor(8) as pool:
        for k, (s, d, row) in enumerate(pool.map(one, jobs), 1):
            if row is not None:
                for col, v in row.items():
                    out.setdefault(col, {}).setdefault(s.replace("USDT", "/USDT"), {})[d] = float(v)
            if k % 500 == 0:
                print(f"  metrics {k}/{len(jobs)}", flush=True)
    frames = {col: pd.DataFrame(v).sort_index() for col, v in out.items()}
    pd.to_pickle(frames, OUT / "metrics.pkl")
    any_ = next(iter(frames.values()))
    print(f"metrics: {list(frames)}; {any_.index[0].date()} → {any_.index[-1].date()}, "
          f"{any_.notna().sum().to_dict()} days")


def fetch_onchain(assets=("btc", "eth")) -> None:
    metrics = "CapMVRVCur,FlowInExNtv,FlowOutExNtv,SplyExNtv"
    url = ("https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?assets={a}&metrics={m}"
           "&frequency=1d&start_time={s}&page_size=10000")
    rows = []
    for a in assets:
        nxt = url.format(a=a, m=metrics, s=START)
        while nxt:
            js = json.loads(_get(nxt))
            rows += js["data"]
            nxt = js.get("next_page_url")
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    out = {}
    for m in metrics.split(","):
        if m in df:
            p = df.pivot(index="time", columns="asset", values=m).astype(float)
            p.columns = [f"{c.upper()}/USDT" for c in p.columns]
            out[m] = p[p.index < TODAY].sort_index()
    pd.to_pickle(out, OUT / "onchain.pkl")
    print("onchain: " + ", ".join(f"{k} {v.notna().sum().to_dict()}" for k, v in out.items()))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    if part in ("onchain", "all"):
        fetch_onchain()
    if part in ("metrics", "all"):
        fetch_metrics()
    if part in ("taker", "all"):
        fetch_taker()


if __name__ == "__main__":
    main()
