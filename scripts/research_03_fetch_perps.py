#!/usr/bin/env python3
"""Fetch Binance USDT-M perp daily closes + funding history for every coin that
was ever in the PIT top-30 spot universe. Cached to data/carry/perp_panel.pkl.

    python scripts/research_03_fetch_perps.py [--refresh]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from trading.research.candidates import universe_and_costs
from trading.research.carry import NON_CRYPTO, fetch_perp_panel

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    d = pd.read_pickle(ROOT / "data" / "basket_momentum" / "ohlcv_1d.pkl")
    univ, _ = universe_and_costs(d["close"], d["volume"], universe_n=30)
    bases = [c.split("/")[0] for c in univ.columns[univ.any()]]
    bases = [b for b in bases if b.isascii() and b not in NON_CRYPTO]
    print(f"{len(bases)} coins", flush=True)
    panel = fetch_perp_panel(bases, refresh=args.refresh)
    print({k: v.shape for k, v in panel.items()})


if __name__ == "__main__":
    main()
