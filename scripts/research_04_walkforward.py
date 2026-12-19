#!/usr/bin/env python3
"""Walk-forward tests over pre-declared grids, logged to the journal.

    python scripts/research_04_walkforward.py trend   # 12 configs (docs/STRATEGY_PLAN.md, P1)
    python scripts/research_04_walkforward.py carry   # 9 configs; needs research_03_fetch_perps.py
    python scripts/research_04_walkforward.py combo   # inverse-vol blend of the two OOS streams

Folds: train 2y, test 6m, rolling, from 2021-06-01 up to the locked holdout
(2025-11-01). Grids below were fixed before running; don't edit them after
seeing results. Add a new idea with a new grid instead.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from trading.research.candidates import (
    DAYS, TrendParams, btc_buy_hold, run_weights, trend_weights, universe_and_costs,
)
from trading.research.journal import Journal
from trading.research.walkforward import fold_dates, walk_forward

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "basket_momentum" / "ohlcv_1d.pkl"
WF_START, HOLDOUT_START = "2021-06-01", "2025-11-01"
FOLDS = fold_dates(WF_START, HOLDOUT_START, train_days=730, test_days=182)
COST_MODEL = "spot: fee 10bps + ADV-scaled slippage (20-200bps/side)"

TREND_IDEA = "Multi-horizon trend, top-20 basket (long/flat)"
CARRY_IDEA = dict(
    title="Funding carry: long spot / short perp",
    hypothesis="Perps with persistently positive funding keep paying it; a delta-neutral "
    "long-spot/short-perp book earns that funding with little market exposure.",
    rationale="Leveraged longs pay to hold perps in bull phases. The trade is uncorrelated "
    "with trend by construction, so it diversifies the trend book.",
    tags="carry,funding,perps,market-neutral",
)
COMBO_IDEA = dict(
    title="Trend + carry, inverse-vol blend",
    hypothesis="Two low-correlation books blended together beat either alone.",
    rationale="With correlation near 0, combined Sharpe ~ sqrt(S1^2 + S2^2).",
    tags="portfolio,combo",
)

TREND_GRID = [
    TrendParams(lookbacks=lb, target_vol=tv, universe_n=un)
    for lb, tv, un in itertools.product(((20, 60, 120), (30, 90, 180), (60, 120)), (0.2, 0.3), (10, 20))
]


def _carry_grid():
    from trading.research.carry import CarryParams
    return [CarryParams(lookback_days=lb, enter_apr=e, exit_apr=e / 2)
            for lb, e in itertools.product((3, 7, 14), (0.05, 0.10, 0.20))]


def _label(p) -> str:
    d = p.to_dict()
    if "lookbacks" in d:
        return f"lb{'-'.join(map(str, d['lookbacks']))}_tv{d['target_vol']}_top{d['universe_n']}"
    return f"fund{d['lookback_days']}d_enter{d['enter_apr']:.0%}"


def _log_wf(j: Journal, idea_id: int, name: str, wf, btc, params: dict, universe: str, cost_model: str,
            n_trials: int, notes: str):
    idx = wf.net_ret.index
    res = j.log_run(
        idea_id, name, wf.net_ret, periods_per_year=DAYS, split="walk_forward", params=params,
        gross_ret=wf.gross_ret, turnover=wf.turnover, benchmark_ret=btc.reindex(idx),
        universe=universe, timeframe="1d", cost_model=cost_model, n_trials=n_trials,
        trial_sharpe_std=float(wf.config_test_sharpes.std()),
        extra_metrics={
            "avg_gross_exposure": float(wf.gross_exposure.mean()),
            "grid_mean_test_sharpe": float(wf.config_test_sharpes.mean()),
            "grid_min_test_sharpe": float(wf.config_test_sharpes.min()),
        },
        notes=notes,
    )
    art = ROOT / j.experiment(res.experiment_id)["artifact_dir"]
    wf.folds.to_csv(art / "folds.csv", index=False)
    wf.config_test_sharpes.rename("test_span_sharpe").to_csv(art / "grid_sharpes.csv")
    pd.DataFrame({"net_ret": wf.net_ret}).to_csv(art / "oos_stream.csv")
    m = res.metrics
    print(wf.folds[["test_start", "test_end", "chosen", "train_sharpe", "test_sharpe", "test_return"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\n{name}: OOS Sharpe {m['sharpe']:.2f} | 2x cost {m.get('sharpe_2x_cost', float('nan')):.2f} | "
          f"DSR {m['dsr']:.2f} (n_trials={n_trials}) | maxDD {m['max_drawdown']:.1%} | "
          f"beta {m.get('beta', float('nan')):.2f} | CAGR {m['cagr']:.1%} | "
          f"{'PASS' if res.passed else 'fail'} (exp #{res.experiment_id})")
    print(f"  context: BTC Sharpe same window {m.get('benchmark_sharpe', float('nan')):.2f} | "
          f"alpha {m.get('alpha_ann', float('nan')):.1%}/yr t={m.get('alpha_tstat', float('nan')):.2f} | "
          f"grid test Sharpes {m['grid_min_test_sharpe']:.2f}..mean {m['grid_mean_test_sharpe']:.2f} | "
          f"DSR hurdle {m['dsr_hurdle_sharpe']:.2f}")
    for k, g in res.gates.items():
        if not g["passed"]:
            print(f"  {'FAILED' if g['hard'] else 'warn'}: {g['label']} (value {g['value']})")
    return res


def run_trend(j: Journal, closes, volume, btc):
    runs = {}
    for p in TREND_GRID:
        univ, cost = universe_and_costs(closes, volume, universe_n=p.universe_n)
        runs[_label(p)] = run_weights(closes, trend_weights(closes, univ, p), cost)
    wf = walk_forward(runs, FOLDS, switch_cost_bps=40)
    idea = j.add_idea(TREND_IDEA, "see research_01_baselines.py")
    n_trials = j.n_runs(idea) + len(TREND_GRID)
    _log_wf(j, idea, "trend_wf_12grid", wf, btc,
            {"grid": [_label(p) for p in TREND_GRID], "train_days": 730, "test_days": 182},
            "PIT top-10/20 by 30d USD volume, Binance spot", COST_MODEL, n_trials,
            "Walk-forward over 12 pre-declared configs; config switch charged 40bps per unit turnover.")


def _carry_runs(closes, volume):
    from trading.research.carry import CACHE, run_carry
    if not CACHE.exists():
        raise SystemExit("No perp data. Run: python scripts/research_03_fetch_perps.py")
    perp = pd.read_pickle(CACHE)
    univ, cost = universe_and_costs(closes, volume, universe_n=30)
    return {_label(p): run_carry(closes, perp["perp_close"], perp["funding"], cost, univ, p) for p in _carry_grid()}


def run_carry_wf(j: Journal, closes, volume, btc):
    runs = _carry_runs(closes, volume)
    wf = walk_forward(runs, FOLDS, switch_cost_bps=60)  # two legs
    idea = j.add_idea(**CARRY_IDEA)
    n_trials = j.n_runs(idea) + len(runs)
    _log_wf(j, idea, "carry_wf_9grid", wf, btc,
            {"grid": list(runs), "train_days": 730, "test_days": 182, "capital_multiple": 1.5},
            "PIT top-30 spot with a Binance USDT-M perp",
            "spot ADV model + perp max(6bps, half spot) per side; funding from Binance prints",
            n_trials, "Long spot / short perp only (positive funding). Config switch 60bps per unit.")


def _latest_wf(j: Journal, title: str) -> tuple[pd.Series, int]:
    idea = j.idea_id(title)
    ex = j.experiments(idea) if idea else pd.DataFrame()
    ex = ex[ex["split"] == "walk_forward"] if not ex.empty else ex
    if ex.empty:
        raise SystemExit(f"No walk-forward run for '{title}' yet.")
    row = ex.iloc[0]
    return j.returns(int(row["id"]))["net_ret"], int(row["n_trials"])


def run_combo(j: Journal, btc, method: str = "equal"):
    trend, n_t = _latest_wf(j, TREND_IDEA)
    carry, n_c = _latest_wf(j, CARRY_IDEA["title"])
    both = pd.concat({"trend": trend, "carry": carry}, axis=1).dropna()
    if method == "invvol":
        # NB run #13 used this with a fill bug (weights summed to >1). It also
        # gives a mostly-in-cash sleeve near-infinite weight, so it's kept only
        # for reproducibility; prefer "equal".
        vol = both.rolling(60, min_periods=20).std().shift(1).clip(lower=0.02 / np.sqrt(DAYS))
        w = (1.0 / vol).pipe(lambda inv: inv.div(inv.sum(axis=1), axis=0)).fillna(0.5)
    else:
        w = pd.DataFrame(0.5, index=both.index, columns=both.columns)
    assert np.allclose(w.sum(axis=1), 1.0), "sleeve weights must sum to 1"
    net = (w * both).sum(axis=1).rename("net_ret")
    corr = float(both["trend"].corr(both["carry"]))
    print(f"Daily correlation trend vs carry (OOS): {corr:.2f}; mean weights {w.mean().round(2).to_dict()}")
    idea = j.add_idea(**COMBO_IDEA)
    res = j.log_run(
        idea, f"trend_carry_{method}", net, periods_per_year=DAYS, split="walk_forward",
        params={"method": method, "legs": ["trend_wf_12grid", "carry_wf_9grid"]},
        benchmark_ret=btc.reindex(net.index), universe="trend + carry OOS streams", timeframe="1d",
        cost_model="inherited from legs; reweighting cost not charged",
        n_trials=n_t + n_c + j.n_runs(idea) + 1, extra_metrics={"leg_correlation": corr}, notes="Blend of the two stitched OOS streams.",
    )
    m = res.metrics
    print(f"combo: OOS Sharpe {m['sharpe']:.2f} | DSR {m['dsr']:.2f} (n_trials={m['n_trials']:.0f}) | "
          f"maxDD {m['max_drawdown']:.1%} | beta {m.get('beta', float('nan')):.2f} | CAGR {m['cagr']:.1%} | "
          f"{'PASS' if res.passed else 'fail'} (exp #{res.experiment_id})")
    print(f"  context: BTC Sharpe same window {m.get('benchmark_sharpe', float('nan')):.2f} | "
          f"alpha t={m.get('alpha_tstat', float('nan')):.2f} | DSR hurdle {m['dsr_hurdle_sharpe']:.2f}")
    for k, g in res.gates.items():
        if not g["passed"]:
            print(f"  {'FAILED' if g['hard'] else 'warn'}: {g['label']} (value {g['value']})")
    if res.gates["sharpe_2x_cost"]["value"] is None:
        print("  (2x-cost gate can't be computed on a blend of net streams: check each leg's own 2x-cost result)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["trend", "carry", "combo"])
    ap.add_argument("--db", default=None)
    ap.add_argument("--combo-method", choices=["equal", "invvol"], default="equal")
    args = ap.parse_args()
    j = Journal(args.db) if args.db else Journal()
    payload = pd.read_pickle(PANEL)
    closes, volume = payload["close"], payload["volume"]
    btc = btc_buy_hold(closes)
    print("Folds:", ", ".join(f"{a.date()}→{b.date()}" for _, a, b in FOLDS), "\n")
    if args.which == "trend":
        run_trend(j, closes, volume, btc)
    elif args.which == "carry":
        run_carry_wf(j, closes, volume, btc)
    else:
        run_combo(j, btc, args.combo_method)


if __name__ == "__main__":
    main()
