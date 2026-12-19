#!/usr/bin/env python3
"""Ideas meant to earn in falling markets, on perps: dev walk-forward, then one holdout pass.

    python scripts/research_09_bear_ideas.py dev       # D and F, test span 2023-06 → 2025-10
    python scripts/research_09_bear_ideas.py holdout   # only ideas that cleared the dev bar, once

Declared 2026-12-11 before running:
  D  trend long/short on perps: lookbacks {(20,60,120),(30,90,180),(60,120)} x universe {10,20}; 6 configs
  F  funding long/short: lookback {7,30}d x quantile {0.2,0.33}, top-30; 4 configs
  Costs: perps, taker, max(6 bps, half the spot ADV cost) per side; funding paid/earned per leg.
  Holdout bar: dev net Sharpe >= 0.5 and Sharpe at 2x costs >= 0.25.
Caveat: these ideas were chosen knowing the holdout was a bear market (from the trend and
carry holdouts), so the holdout is not blind for them. Forward paper is the clean test.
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

from research_04_walkforward import FOLDS, HOLDOUT_START, PANEL  # noqa: E402
from trading.research.candidates import DAYS, btc_buy_hold  # noqa: E402
from trading.research.carry import CACHE  # noqa: E402
from trading.research.journal import Journal  # noqa: E402
from trading.research.metrics import sharpe  # noqa: E402
from trading.research.perp_ls import FundingLSParams, TrendLSParams, run_funding_ls, run_trend_ls  # noqa: E402
from trading.research.walkforward import fold_dates, walk_forward  # noqa: E402

TS_HOLDOUT = pd.Timestamp(HOLDOUT_START, tz="UTC")
COST = "perps, taker: max(6bps, half spot ADV cost) per side; funding paid by longs / earned by shorts"
CAVEAT = "Chosen knowing the holdout was a bear market: holdout not blind for this idea."
IDEAS = {
    "D": dict(
        title="Trend long/short on perps",
        hypothesis="Same multi-horizon trend vote, but downtrending coins are shorted instead of sold, "
                   "so the book can earn in a falling market.",
        tags="trend,long-short,perps,bear",
        grid=[TrendLSParams(lookbacks=lb, universe_n=un)
              for lb, un in itertools.product(((20, 60, 120), (30, 90, 180), (60, 120)), (10, 20))],
        label=lambda p: f"lsTrend_lb{'-'.join(map(str, p.lookbacks))}_top{p.universe_n}",
        run=run_trend_ls,
    ),
    "F": dict(
        title="Funding long/short (short crowded longs)",
        hypothesis="Short the perps with the highest trailing funding, long the lowest. Earns the funding "
                   "spread on both legs; crowded longs should also underperform, especially in sell-offs.",
        tags="funding,long-short,perps,market-neutral,bear",
        grid=[FundingLSParams(lookback_days=lb, quantile=q) for lb, q in itertools.product((7, 30), (0.2, 0.33))],
        label=lambda p: f"fundLS_{p.lookback_days}d_q{p.quantile:.2f}",
        run=run_funding_ls,
    ),
}


def _trend_stream(j: Journal, name: str):
    ex = j.experiments()
    ex = ex[ex["name"] == name]
    return j.returns(int(ex.iloc[0]["id"]))["net_ret"] if not ex.empty else None


def run_idea(j, key, phase, closes, volume, pc, fu, folds, btc):
    c = IDEAS[key]
    idea = j.idea_id(c["title"]) or j.add_idea(c["title"], c["hypothesis"], rationale=CAVEAT, tags=c["tags"],
                                              status="testing")
    ex = j.experiments(idea)
    split = "walk_forward" if phase == "dev" else "holdout"
    if not ex.empty and (ex["split"] == split).any():
        print(f"{key}: {split} already logged; not repeating.")
        return
    if phase == "holdout":
        dev = ex[ex["split"] == "walk_forward"]
        if dev.empty:
            print(f"{key}: no dev run; skipping.")
            return
        m = j.experiment(int(dev.iloc[0]["id"]))["metrics"]
        if not (m["sharpe"] >= 0.5 and m.get("sharpe_2x_cost", -9) >= 0.25):
            print(f"{key}: dev Sharpe {m['sharpe']:.2f}, 2x cost {m.get('sharpe_2x_cost', float('nan')):.2f}: "
                  f"below the holdout bar; holdout stays unused.")
            return
    runs = {c["label"](p): c["run"](closes, volume, pc, fu, p) for p in c["grid"]}
    wf = walk_forward(runs, folds, switch_cost_bps=20)
    n_trials = int(ex["n_trials"].max()) if not ex.empty else len(runs)
    net, span = wf.net_ret, wf.net_ret.index
    res = j.log_run(
        idea, f"{key}_{'wf' if phase == 'dev' else 'holdout'}_{len(runs)}grid", net, periods_per_year=DAYS,
        split=split, params={"grid": list(runs), "train_days": 730, "test_days": 182},
        gross_ret=wf.gross_ret, turnover=wf.turnover, benchmark_ret=btc.reindex(span),
        universe="PIT top-N spot by 30d USD volume, with Binance USDT-M perp", timeframe="1d", cost_model=COST,
        n_trials=n_trials, trial_sharpe_std=float(wf.config_test_sharpes.std()),
        extra_metrics={"avg_gross_exposure": float(wf.gross_exposure.mean())}, notes=f"{phase}. {CAVEAT}",
    )
    art = ROOT / j.experiment(res.experiment_id)["artifact_dir"]
    wf.folds.to_csv(art / "folds.csv", index=False)
    wf.config_test_sharpes.rename("test_span_sharpe").to_csv(art / "grid_sharpes.csv")
    m = res.metrics
    b = btc.reindex(span)
    print(f"\n== {key}: {c['title']} [{phase.upper()}] {span[0].date()} → {span[-1].date()} (exp #{res.experiment_id})")
    print(wf.folds[["test_start", "test_end", "chosen", "train_sharpe", "test_sharpe", "test_return"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"  return {(1 + net).prod() - 1:+.1%} | CAGR {m['cagr']:.1%} | Sharpe {m['sharpe']:.2f} | "
          f"2x cost {m.get('sharpe_2x_cost', np.nan):.2f} | maxDD {m['max_drawdown']:.1%} | vol {m['ann_vol']:.1%} | "
          f"beta {m.get('beta', np.nan):.2f} | DSR {m['dsr']:.2f} (n={n_trials})")
    print(f"  gross {wf.gross_ret.mean() * DAYS:.1%}/yr, costs {(wf.gross_ret - net).mean() * DAYS:.1%}/yr, "
          f"turnover {wf.turnover.mean() * DAYS:.1f}x/yr, avg gross exposure {wf.gross_exposure.mean():.0%}")
    print(f"  BTC same window: return {(1 + b).prod() - 1:+.1%}, Sharpe {sharpe(b, DAYS):.2f}")
    print("  each config over the span: " + ", ".join(f"{k} {v:.2f}" for k, v in wf.config_test_sharpes.items()))
    tr = _trend_stream(j, "trend_wf_12grid" if phase == "dev" else "trend_holdout")
    if tr is not None:
        both = pd.concat({"x": net, "t": tr}, axis=1).dropna()
        print(f"  correlation with long-only trend: {both['x'].corr(both['t']):.2f}")
    f = lambda x: (1 + x).prod() - 1  # noqa: E731
    q = pd.DataFrame({"s": net.resample("QE").apply(f), "b": b.resample("QE").apply(f)})
    print("  quarterly (strategy/BTC): " + "  ".join(f"{i.year}Q{i.quarter} {r.s:+.1%}/{r.b:+.0%}" for i, r in q.iterrows()))
    fails = [g["label"] for g in res.gates.values() if g["hard"] and not g["passed"]]
    print(f"  {'PASS all hard gates' if res.passed else 'failed: ' + '; '.join(fails)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["dev", "holdout"])
    ap.add_argument("--only", choices=list(IDEAS), default=None)
    args = ap.parse_args()
    j = Journal()
    d = pd.read_pickle(PANEL)
    closes, volume = d["close"], d["volume"]
    perp = pd.read_pickle(CACHE)
    pc, fu = perp["perp_close"], perp["funding"]
    if args.phase == "dev":
        keep = closes.index < TS_HOLDOUT
        closes, volume = closes.loc[keep], volume.loc[keep]
        pc, fu = pc.loc[pc.index < TS_HOLDOUT], fu.loc[fu.index < TS_HOLDOUT]
        folds = FOLDS
    else:
        end = closes.index[-1] + pd.Timedelta(days=1)
        folds = fold_dates((TS_HOLDOUT - pd.Timedelta(days=730)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        assert folds[0][1] == TS_HOLDOUT
    btc = btc_buy_hold(closes)
    for key in ([args.only] if args.only else IDEAS):
        run_idea(j, key, args.phase, closes, volume, pc, fu, folds, btc)


if __name__ == "__main__":
    main()
