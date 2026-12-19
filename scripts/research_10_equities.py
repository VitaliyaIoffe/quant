#!/usr/bin/env python3
"""Equity/ETF strategies: walk-forward on dev, then one holdout pass.

    python scripts/research_10_equities.py dev       # tests 2013 → 2025-10 (train 5y / test 1y)
    python scripts/research_10_equities.py holdout   # 2025-11-01 → latest bar, once (blind for equities)

Declared 2026-12-11 before any equity backtest (data: Yahoo total-return closes):
  E1 cross-asset TSMOM on 12 asset-class ETFs: lookbacks {(63,126,252), (252,)} x target vol {8%, 12%}
  E2 sector momentum on 9 SPDRs: lookback {126, 252} (skip 21) x top-k {3, 4}, absolute filter vs T-bills
  E3 risk parity (inverse 60d vol) on the 12 asset-class ETFs, one config
  Monthly rebalance, 5 bps per side, returns in excess of 3m T-bills.
  Holdout bar: dev Sharpe >= 0.5 and Sharpe at 2x costs >= 0.25.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from trading.research.equities import (  # noqa: E402
    TDAYS, RiskParityParams, SectorParams, TsmomParams, benchmark, load_etfs, risk_parity_weights,
    run_etf_book, sector_weights, tsmom_weights,
)
from trading.research.journal import Journal  # noqa: E402
from trading.research.metrics import sharpe  # noqa: E402
from trading.research.walkforward import fold_dates, walk_forward  # noqa: E402

HOLDOUT = pd.Timestamp("2025-11-01", tz="UTC")
TRAIN, TEST = 5 * 365, 365
DEV_FOLDS = fold_dates("2008-06-01", "2025-11-01", train_days=TRAIN, test_days=TEST)
COST = "ETFs: 5 bps per side (IBKR commission + half spread); returns in excess of 3m T-bills"

IDEAS = {
    "E1": dict(title="Equities E1: cross-asset time-series momentum",
               hypothesis="Asset classes that beat cash over 3-12 months keep doing so; long/flat, vol-targeted.",
               tags="equities,etf,trend",
               grid=[TsmomParams(lookbacks=lb, target_vol=tv) for lb, tv in itertools.product(((63, 126, 252), (252,)), (0.08, 0.12))],
               label=lambda p: f"tsmom_lb{'-'.join(map(str, p.lookbacks))}_tv{p.target_vol}",
               build=lambda c, rf, a, s, p: tsmom_weights(c, rf, a, p)),
    "E2": dict(title="Equities E2: sector momentum with absolute filter",
               hypothesis="Sectors with the best 6-12 month returns (skipping the last month) keep outperforming; "
                          "cash when they don't beat T-bills.",
               tags="equities,etf,momentum,sectors",
               grid=[SectorParams(lookback=lb, top_k=k) for lb, k in itertools.product((126, 252), (3, 4))],
               label=lambda p: f"sector_lb{p.lookback}_top{p.top_k}",
               build=lambda c, rf, a, s, p: sector_weights(c, rf, s, p)),
    "E3": dict(title="Equities E3: risk parity across asset classes",
               hypothesis="Inverse-vol weighting across 12 asset classes earns a better risk-adjusted return than "
                          "equities alone (diversified risk premia).",
               tags="equities,etf,risk-parity",
               grid=[RiskParityParams()],
               label=lambda p: "riskparity_v60",
               build=lambda c, rf, a, s, p: risk_parity_weights(c, rf, a, p)),
}


def run_idea(j, key, phase, close, rf, assets, sectors, folds, spy, sixty):
    c = IDEAS[key]
    idea = j.idea_id(c["title"]) or j.add_idea(c["title"], c["hypothesis"], tags=c["tags"], status="testing",
                                              rationale="Declared 2026-12-11 with research_10_equities.py")
    ex = j.experiments(idea)
    split = "walk_forward" if phase == "dev" else "holdout"
    if not ex.empty and (ex["split"] == split).any():
        print(f"{key}: {split} already logged; not repeating.")
        return
    if phase == "holdout":
        dev = ex[ex["split"] == "walk_forward"]
        m = j.experiment(int(dev.iloc[0]["id"]))["metrics"] if not dev.empty else None
        if m is None or not (m["sharpe"] >= 0.5 and m.get("sharpe_2x_cost", -9) >= 0.25):
            print(f"{key}: below the holdout bar on dev; holdout stays unused.")
            return
    runs = {c["label"](p): run_etf_book(close, rf, c["build"](close, rf, assets, sectors, p)) for p in c["grid"]}
    wf = walk_forward(runs, folds, periods_per_year=TDAYS, switch_cost_bps=5)
    n_trials = int(ex["n_trials"].max()) if not ex.empty else len(runs)
    net, span = wf.net_ret, wf.net_ret.index
    res = j.log_run(
        idea, f"{key}_{'wf' if phase == 'dev' else 'holdout'}", net, periods_per_year=TDAYS, split=split,
        params={"grid": list(runs), "train_days": TRAIN, "test_days": TEST}, gross_ret=wf.gross_ret,
        turnover=wf.turnover, benchmark_ret=spy.reindex(span), universe="12 asset-class ETFs / 9 SPDR sectors",
        timeframe="1d", cost_model=COST, n_trials=n_trials,
        trial_sharpe_std=float(wf.config_test_sharpes.std()) if len(runs) > 1 else None,
        extra_metrics={"avg_gross_exposure": float(wf.gross_exposure.mean())}, notes=phase,
    )
    art = ROOT / j.experiment(res.experiment_id)["artifact_dir"]
    wf.folds.to_csv(art / "folds.csv", index=False)
    m = res.metrics
    yrs = len(net) / TDAYS
    print(f"\n== {key}: {c['title']} [{phase.upper()}] {span[0].date()} → {span[-1].date()} "
          f"({yrs:.1f}y, exp #{res.experiment_id})")
    if len(wf.folds) <= 3:
        print(wf.folds[["test_start", "test_end", "chosen", "train_sharpe", "test_sharpe", "test_return"]]
              .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"  excess return {(1 + net).prod() - 1:+.1%} | {m['cagr']:.1%}/yr | Sharpe {m['sharpe']:.2f} | "
          f"2x cost {m.get('sharpe_2x_cost', np.nan):.2f} | maxDD {m['max_drawdown']:.1%} | vol {m['ann_vol']:.1%} | "
          f"beta SPY {m.get('beta', np.nan):.2f} | DSR {m['dsr']:.2f} (n={n_trials}) | turnover {m.get('annual_turnover', np.nan):.1f}x")
    for nm, b in (("SPY", spy), ("60/40", sixty)):
        bb = b.reindex(span)
        print(f"  {nm} same window: excess {(1 + bb).prod() - 1:+.1%}, Sharpe {sharpe(bb, TDAYS):.2f}, "
              f"maxDD {((1 + bb).cumprod() / (1 + bb).cumprod().cummax() - 1).min():.1%}")
    if len(runs) > 1:
        print("  each config over the span: " + ", ".join(f"{k} {v:.2f}" for k, v in wf.config_test_sharpes.items()))
    yr = net.groupby(net.index.year).apply(lambda x: (1 + x).prod() - 1)
    print("  by year: " + " ".join(f"{y}:{v:+.0%}" for y, v in yr.items()))
    fails = [g["label"] for g in res.gates.values() if g["hard"] and not g["passed"]]
    print(f"  {'PASS all hard gates' if res.passed else 'failed: ' + '; '.join(fails)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["dev", "holdout"])
    args = ap.parse_args()
    j = Journal()
    close, rf, assets, sectors = load_etfs(str(ROOT / "data/equities/etf_daily.pkl"))
    if args.phase == "dev":
        keep = close.index < HOLDOUT
        close, rf = close.loc[keep], rf.loc[keep]
        folds = DEV_FOLDS
    else:
        end = close.index[-1] + pd.Timedelta(days=1)
        folds = fold_dates((HOLDOUT - pd.Timedelta(days=TRAIN)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"),
                           train_days=TRAIN, test_days=TEST)
        assert folds[0][1] == HOLDOUT
    spy, sixty = benchmark(close, rf, "spy"), benchmark(close, rf, "60_40")
    for key in IDEAS:
        run_idea(j, key, args.phase, close, rf, assets, sectors, folds, spy, sixty)


if __name__ == "__main__":
    main()
