#!/usr/bin/env python3
"""Seed the research journal with pre-registered baselines.

Uses the cached daily panel (data/basket_momentum/ohlcv_1d.pkl, built by
crypto_11_basket_momentum_phase0.py). Parameters below are fixed before
looking at results; do not tune them here. Tune in a separate run that logs
every grid point (so n_trials is honest).

The last 12 months are a locked holdout. They are only scored with
``--holdout``, which should be run once per idea, after tuning is finished.

    python scripts/research_01_baselines.py
    streamlit run app.py   # -> "Research Lab" page in the sidebar
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from trading.research.candidates import (
    DAYS,
    TrendParams,
    XsParams,
    btc_buy_hold,
    run_weights,
    split_dev_holdout,
    trend_weights,
    universe_and_costs,
    xs_weights,
)
from trading.research.journal import Journal

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "basket_momentum" / "ohlcv_1d.pkl"
PHASE0_OOS = ROOT / "data" / "basket_momentum" / "oos_equity.csv"
HOLDOUT_START = "2025-11-01"
COST_MODEL = "fee 10bps + ADV-scaled slippage, floor 20bps, cap 200bps per side"

IDEAS = {
    "trend": dict(
        title="Multi-horizon trend, top-20 basket (long/flat)",
        hypothesis="Coins with positive 20/60/120d returns keep drifting up; going to cash "
        "in downtrends avoids crypto's large drawdowns.",
        rationale="Time-series momentum is the most documented crypto anomaly; long/flat "
        "is spot-tradeable in TWSQ. Inverse-vol sizing stops alts dominating risk.",
        tags="trend,tsmom,long-only,daily",
    ),
    "xs_mom": dict(
        title="Cross-sectional momentum L/S, top-30",
        hypothesis="Recent 30d winners beat recent losers over the next week, net of beta.",
        rationale="Market-neutral variant of the Phase 0 basket. Needs shorts (perps).",
        tags="cross-sectional,momentum,market-neutral,needs-perps",
    ),
    "xs_rev": dict(
        title="Cross-sectional weekly reversal L/S, top-30",
        hypothesis="Last week's losers beat last week's winners (liquidity provision).",
        rationale="Short-horizon reversal is documented in equities and crypto; "
        "turnover is the risk.",
        tags="cross-sectional,reversal,market-neutral,needs-perps",
    ),
    "phase0": dict(
        title="Basket momentum long-only top-k (Phase 0)",
        hypothesis="Top-k 30-90d winners in the PIT top-20 outperform.",
        rationale="Already run by crypto_11 with walk-forward over 12 configs.",
        tags="cross-sectional,momentum,long-only",
    ),
    "bench": dict(
        title="Benchmark: BTC buy & hold",
        hypothesis="Reference only. Strategies should beat this on Sharpe or be uncorrelated.",
        tags="benchmark",
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--holdout", action="store_true", help="also score the locked holdout year")
    ap.add_argument("--db", default=None)
    args = ap.parse_args()

    payload = pd.read_pickle(PANEL)
    closes, volume = payload["close"], payload["volume"]
    j = Journal(args.db) if args.db else Journal()
    ids = {k: j.add_idea(**v) for k, v in IDEAS.items()}
    btc = btc_buy_hold(closes)

    def log(key, name, run, params, universe, extra_note=""):
        splits = [("in_sample", *split_dev_holdout(run.net_ret, HOLDOUT_START)[:1])]
        if args.holdout:
            splits.append(("holdout", split_dev_holdout(run.net_ret, HOLDOUT_START)[1]))
        for split, net in splits:
            idx = net.index
            res = j.log_run(
                ids[key], name, net,
                periods_per_year=DAYS, split=split, params=params,
                gross_ret=run.gross_ret.reindex(idx), turnover=run.turnover.reindex(idx),
                benchmark_ret=btc.reindex(idx), universe=universe, timeframe="1d",
                cost_model=COST_MODEL,
                extra_metrics={"avg_gross_exposure": float(run.gross_exposure.reindex(idx).mean())},
                notes=extra_note,
            )
            m = res.metrics
            print(f"[{split:9}] {name:38} Sharpe {m.get('sharpe', float('nan')):5.2f} | "
                  f"2x cost {m.get('sharpe_2x_cost', float('nan')):5.2f} | "
                  f"maxDD {m.get('max_drawdown', float('nan')):6.1%} | beta {m.get('beta', float('nan')):5.2f} | "
                  f"gates {'PASS' if res.passed else 'fail'} (exp #{res.experiment_id})")

    # warm-up: drop the first 120 days so every lookback is defined
    start = closes.index[0] + pd.Timedelta(days=150)

    # Two trials: v1 per-name sizing (overshot the vol target to ~48%),
    # v2 sizes on the book's own trailing vol. Both are logged so n_trials = 2.
    univ, cost = universe_and_costs(closes, volume, universe_n=20)
    for name, tp in (
        ("trend_mh_top20_naive_vol", TrendParams(vol_method="naive")),
        ("trend_mh_top20_book_vol", TrendParams(vol_method="portfolio")),
    ):
        run = _trim(run_weights(closes, trend_weights(closes, univ, tp), cost), start)
        log("trend", name, run, tp.to_dict(), "PIT top-20 by 30d USD volume, Binance spot")

    for key, xp in (("xs_mom", XsParams()), ("xs_rev", XsParams(lookback=7, skip=0, reverse=True))):
        univ, cost = universe_and_costs(closes, volume, universe_n=xp.universe_n)
        run = _trim(run_weights(closes, xs_weights(closes, univ, xp), cost), start)
        log(key, f"{key}_default", run, xp.to_dict(), "PIT top-30 by 30d USD volume, Binance spot as perp proxy",
            "Perp funding not modelled.")

    # Benchmark (no costs, always in market)
    bench = btc.loc[btc.index >= start]
    dev, hold = split_dev_holdout(bench, HOLDOUT_START)
    for split, s in [("in_sample", dev)] + ([("holdout", hold)] if args.holdout else []):
        j.log_run(ids["bench"], "btc_buy_hold", s, periods_per_year=DAYS, split=split,
                  benchmark_ret=s, universe="BTC/USDT", timeframe="1d", cost_model="none")

    # Existing Phase 0 walk-forward result, if present (already out-of-sample)
    if PHASE0_OOS.exists() and j.n_runs(ids["phase0"]) == 0:
        oos = pd.read_csv(PHASE0_OOS, index_col=0, parse_dates=True)
        j.log_run(
            ids["phase0"], "phase0_walkforward_oos", oos["net_ret"], periods_per_year=DAYS,
            split="walk_forward", gross_ret=oos["gross_ret"], benchmark_ret=btc.reindex(oos.index),
            universe="PIT top-20 by USD volume", timeframe="1d", n_trials=12,
            cost_model=COST_MODEL, notes="Imported from crypto_11 output; 12-config grid per fold.",
        )
        j.update_idea(ids["phase0"], status="rejected",
                      notes="Stitched OOS Sharpe -0.21 after costs; failed the 0.30 Phase 0 gate.")
    j.update_idea(ids["bench"], status="idea")
    print(f"\nJournal: {j.db_path}")


def _trim(run, start):
    from trading.research.candidates import PanelRun
    m = run.net_ret.index >= start
    return PanelRun(run.net_ret[m], run.gross_ret[m], run.turnover[m], run.weights[m], run.gross_exposure[m])


if __name__ == "__main__":
    main()
