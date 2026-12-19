#!/usr/bin/env python3
"""Forward paper test (shadow book) of idea L: fade retail positioning on the BTC perp.

    python scripts/paper_03_positioning.py            # update data, record new decisions, score
    python scripts/paper_03_positioning.py --no-fetch # score only

Frozen 2026-12-12, before the first paper decision. Do not edit: a change means a new paper
strategy with a new name.
  L  SignalParams(kind="retail_fade", window=90, assets=("BTC/USDT",)): signal =
     clip(-z/2, -1, 1), z = 90-day z-score of log(all-account long/short ratio, last 5-min sample of
     the UTC day); BTC perp sized to 25% target vol, gross <= 1, 5% no-trade buffer;
     6 bps per side; funding paid/earned. (The config the walk-forward picked for the latest folds.)

Input: Binance daily metrics archive (history, data/flow/metrics.pkl) plus, for days not yet in the
archive, the live 5-min globalLongShortAccountRatio sample stamped 23:55 (checked equal to the
archive value). Those live values are appended to data/paper/btc_long_short_ratio.csv with their
source and fetch time.

Ledger: data/paper/positioning_decisions.csv (append-only, recorded_at; rows written more than 36h
after their bar are flagged backfilled). PnL: data/paper/positioning_pnl.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from trading.research import BPS  # noqa: E402
from trading.research.carry import CACHE, update_perp_panel  # noqa: E402
from trading.research.flow_ideas import SignalParams, _sized, raw_signal  # noqa: E402
from trading.research.metrics import sharpe  # noqa: E402

OUT = ROOT / "data" / "paper"
LEDGER = OUT / "positioning_decisions.csv"
LIVE = OUT / "btc_long_short_ratio.csv"
ARCHIVE = ROOT / "data" / "flow" / "metrics.pkl"
START = pd.Timestamp("2026-12-12", tz="UTC")   # first bar decided after the freeze
SYM = "BTC/USDT"
L = SignalParams(kind="retail_fade", window=90, assets=(SYM,))
COL = "count_long_short_ratio"


def ratio_series() -> pd.Series:
    s = pd.read_pickle(ARCHIVE)[COL][SYM]  # keep missing days: the rolling window counts calendar days
    if LIVE.exists():
        live = pd.read_csv(LIVE)
        live = pd.Series(live["value"].to_numpy(), index=pd.to_datetime(live["date"], utc=True))
        s = pd.concat([s, live[~live.index.isin(s.index)]]).sort_index()
    return s


def update_ratio() -> pd.Timestamp:
    """Append the 23:55 live sample for every complete day missing from archive + live file."""
    have = ratio_series()
    url = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio?symbol=BTCUSDT&period=5m&limit=500"
    with urllib.request.urlopen(url, timeout=30) as r:
        js = json.load(r)
    s = pd.Series({pd.Timestamp(x["timestamp"], unit="ms", tz="UTC"): float(x["longShortRatio"]) for x in js})
    today = pd.Timestamp.now(tz="UTC").floor("D")
    rows = []
    for t, v in s.sort_index().items():
        d = t.floor("D")
        if t.hour == 23 and t.minute == 55 and d < today and d not in have.index:
            rows.append({"date": d.isoformat(), "value": v, "source": "rest_5m_2355",
                         "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")})
    if rows:
        pd.DataFrame(rows).to_csv(LIVE, mode="a", header=not LIVE.exists(), index=False)
    return ratio_series().dropna().index[-1]


def targets(pc: pd.DataFrame, ratio: pd.Series) -> pd.Series:
    data = {COL: ratio.to_frame(SYM)}
    sig = raw_signal(data, L).reindex(pc.index).fillna(0.0)
    return _sized(sig, pc[[SYM]], L.target_vol, L.vol_window, L.max_gross, L.buffer)[SYM]


def record(pc, ratio, last_bar) -> int:
    now = pd.Timestamp.now(tz="UTC")
    done = set()
    if LEDGER.exists():
        done = set(pd.to_datetime(pd.read_csv(LEDGER)["date"], utc=True))
    w = targets(pc.loc[:last_bar], ratio.loc[:last_bar])
    days = [d for d in w.index if START <= d <= last_bar and d not in done]
    rows = [{"date": d.isoformat(), "strategy": "L_retail_fade", "symbol": SYM, "weight": float(w.loc[d]),
             "signal_input": float(ratio.loc[d]), "recorded_at": now.isoformat(timespec="seconds"),
             "backfilled": now - (d + pd.Timedelta(days=1)) > pd.Timedelta(hours=36)} for d in days]
    if rows:
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(LEDGER, mode="a", header=not LEDGER.exists(), index=False)
    return len(rows)


def score(pc, fu) -> pd.DataFrame:
    led = pd.read_csv(LEDGER)
    led["date"] = pd.to_datetime(led["date"], utc=True)
    w = led.set_index("date")["weight"].sort_index()
    idx = pc.index[(pc.index >= w.index[0]) & (pc.index <= w.index[-1] + pd.Timedelta(days=1))]
    pos = w.reindex(idx).ffill().shift(1).fillna(0.0)
    ret = pc[SYM].reindex(idx).pct_change(fill_method=None).fillna(0.0)
    fund = fu[SYM].reindex(idx).fillna(0.0)
    cost = pos.diff().abs().fillna(pos.abs()) * L.cost_bps * BPS
    out = pd.DataFrame({"L": pos * (ret - fund) - cost, "btc": ret, "position": pos})
    return out.iloc[1:]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-fetch", action="store_true")
    args = ap.parse_args()
    if not args.no_fetch:
        last_perp = update_perp_panel()
        last_ratio = update_ratio()
        print(f"data: perps through {last_perp.date()}, long/short ratio through {last_ratio.date()}")
    perp = pd.read_pickle(CACHE)
    pc, fu = perp["perp_close"], perp["funding"]
    ratio = ratio_series()
    last_bar = min(pc[SYM].dropna().index[-1], ratio.dropna().index[-1])
    n = record(pc, ratio, last_bar)
    print(f"recorded decisions for {n} new day(s), through {last_bar.date()}")
    if not LEDGER.exists():
        print(f"no decisions yet: the first is for the {START.date()} bar")
        return
    led = pd.read_csv(LEDGER)
    print(f"latest decision {led['date'].iloc[-1][:10]}: BTC perp weight {led['weight'].iloc[-1]:+.2f} "
          f"(retail long/short ratio {led['signal_input'].iloc[-1]:.2f})")
    pnl = score(pc, fu)
    pnl.to_csv(OUT / "positioning_pnl.csv")
    if pnl.empty:
        print("no scored days yet: a decision earns from the next bar")
        return
    eq = (1 + pnl[["L", "btc"]]).cumprod()
    for c in ("L", "btc"):
        s = sharpe(pnl[c], 365) if len(pnl) > 5 else float("nan")
        print(f"  {c:<4} return {eq[c].iloc[-1] - 1:+.2%} | maxDD {(eq[c] / eq[c].cummax() - 1).min():.2%} | Sharpe {s:.2f}")


if __name__ == "__main__":
    main()
