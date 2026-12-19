#!/usr/bin/env python3
"""Freeze trend candidates on dev data, then run them ONCE on the holdout.

    python scripts/research_06_holdout.py dev       # walk-forward on 2023-06 → 2025-10 (B and C; A is run #11)
    python scripts/research_06_holdout.py holdout   # all candidates, 2025-11-01 → latest bar, once

Candidates, declared 2026-12-06 before any holdout data was looked at:
  A  trend as-is: the 12-config grid of run #11
  B  bigger sizing: same grid with target vol {0.4, 0.6} instead of {0.2, 0.3}
     (realised vol was 13% against a 20–30% target; book was ~19% invested)
  C  BTC regime: same grid as A, alts held only while BTC's own trend vote >= 0.5

Every candidate is a walk-forward procedure (train 2y, pick best config by
train Sharpe, trade it for 6m), not one fixed config. On the holdout the same
procedure just keeps rolling: the first holdout fold trains on 2023-11 → 2025-10.
The holdout run refuses to repeat itself: one holdout row per idea.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from research_04_walkforward import COST_MODEL, FOLDS, HOLDOUT_START, PANEL, TREND_GRID, TREND_IDEA, _label  # noqa: E402
from trading.research.candidates import DAYS, btc_buy_hold, run_weights, trend_weights, universe_and_costs  # noqa: E402
from trading.research.journal import Journal  # noqa: E402
from trading.research.metrics import sharpe  # noqa: E402
from trading.research.walkforward import fold_dates, walk_forward  # noqa: E402

TS_HOLDOUT = pd.Timestamp(HOLDOUT_START, tz="UTC")

GRID_A = TREND_GRID
GRID_B = [dataclasses.replace(p, target_vol={0.2: 0.4, 0.3: 0.6}[p.target_vol]) for p in TREND_GRID]
GRID_C = [dataclasses.replace(p, btc_regime=True) for p in TREND_GRID]

CANDIDATES = {
    "A": dict(title=TREND_IDEA, grid=GRID_A, dev_run="trend_wf_12grid"),
    "B": dict(title="Trend, bigger sizing (target vol 0.4/0.6)", grid=GRID_B, dev_run="trend_big_wf_12grid",
              hypothesis="Same trend signal, twice the risk budget: the book was ~19% invested and ran 13% vol "
                         "against a 20-30% target, so returns were small. Sharpe should be similar, PnL ~2x.",
              tags="trend,sizing"),
    "C": dict(title="Trend + BTC regime filter", grid=GRID_C, dev_run="trend_btcregime_wf_12grid",
              hypothesis="Hold alts only while BTC itself trends up (vote >= 0.5); BTC/ETH keep their own "
                         "trend signal. Alts crash harder than BTC when BTC turns, and recent rallies were BTC-led.",
              tags="trend,regime"),
}


def _label_c(p) -> str:
    return _label(p) + ("_btcreg" if p.btc_regime else "")


def _runs(grid, closes, volume):
    runs = {}
    for p in grid:
        univ, cost = universe_and_costs(closes, volume, universe_n=p.universe_n)
        runs[_label_c(p)] = run_weights(closes, trend_weights(closes, univ, p), cost)
    return runs


def _family_trials(j: Journal) -> int:
    """Trials already spent on the trend family: the largest n_trials logged
    by any of its runs (each grid adds its configs on top of the previous)."""
    best = 0
    for c in CANDIDATES.values():
        i = j.idea_id(c["title"])
        if i:
            ex = j.experiments(i)
            if not ex.empty:
                best = max(best, int(ex["n_trials"].max()))
    return best


def _idea(j: Journal, c: dict) -> int:
    if j.idea_id(c["title"]):
        return j.idea_id(c["title"])
    return j.add_idea(c["title"], c["hypothesis"], rationale="Declared 2026-12-06 with research_06_holdout.py",
                      tags=c["tags"], status="testing")


def _monthly(net: pd.Series, btc: pd.Series) -> pd.DataFrame:
    f = lambda x: (1 + x).prod() - 1  # noqa: E731
    return pd.DataFrame({"strategy": net.resample("ME").apply(f), "btc": btc.reindex(net.index).resample("ME").apply(f)})


def _report(name, res, wf, btc):
    m = res.metrics
    net = wf.net_ret
    eq = (1 + net).cumprod()
    print(f"\n== {name} (exp #{res.experiment_id}) {net.index[0].date()} → {net.index[-1].date()}")
    print(wf.folds[["test_start", "test_end", "chosen", "train_sharpe", "test_sharpe", "test_return"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    b = btc.reindex(net.index)
    print(f"  return {eq.iloc[-1] - 1:+.1%} | Sharpe {m['sharpe']:.2f} | 2x cost {m.get('sharpe_2x_cost', np.nan):.2f} | "
          f"maxDD {m['max_drawdown']:.1%} | vol {m['ann_vol']:.0%} | avg exposure {wf.gross_exposure.mean():.0%} | "
          f"beta {m.get('beta', np.nan):.2f} | DSR {m['dsr']:.2f} (n={m['n_trials']:.0f})")
    print(f"  BTC same window: return {(1 + b).prod() - 1:+.1%}, Sharpe {sharpe(b, DAYS):.2f}, "
          f"maxDD {((1 + b).cumprod() / (1 + b).cumprod().cummax() - 1).min():.1%}")
    fails = [g["label"] for g in res.gates.values() if g["hard"] and not g["passed"]]
    print(f"  {'PASS all hard gates' if res.passed else 'failed: ' + '; '.join(fails)}")


def run_dev(j: Journal, closes, volume, btc):
    for key in ("B", "C"):
        c = CANDIDATES[key]
        idea = _idea(j, c)
        if not j.experiments(idea).empty:
            print(f"{key}: already has a dev run, skipping (log a new idea to change it)")
            continue
        runs = _runs(c["grid"], closes, volume)
        wf = walk_forward(runs, FOLDS, switch_cost_bps=40)
        n = _family_trials(j) + len(runs)
        res = j.log_run(idea, c["dev_run"], wf.net_ret, periods_per_year=DAYS, split="walk_forward",
                        params={"grid": list(runs), "train_days": 730, "test_days": 182, "candidate": key},
                        gross_ret=wf.gross_ret, turnover=wf.turnover, benchmark_ret=btc.reindex(wf.net_ret.index),
                        universe="PIT top-10/20 by 30d USD volume, Binance spot", timeframe="1d",
                        cost_model=COST_MODEL, n_trials=n, trial_sharpe_std=float(wf.config_test_sharpes.std()),
                        extra_metrics={"avg_gross_exposure": float(wf.gross_exposure.mean())},
                        notes=f"Candidate {key} dev walk-forward, frozen before holdout.")
        _report(f"{key}: {c['title']} [dev]", res, wf, btc)


def run_holdout(j: Journal, closes, volume, btc):
    end = closes.index[-1] + pd.Timedelta(days=1)
    folds = fold_dates((TS_HOLDOUT - pd.Timedelta(days=730)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"),
                       train_days=730, test_days=182)
    assert folds[0][1] == TS_HOLDOUT, folds[0]
    for key, c in CANDIDATES.items():
        if not j.idea_id(c["title"]):
            raise SystemExit(f"Candidate {key} has no dev run. Run `dev` first.")
    for key, c in CANDIDATES.items():
        idea = j.idea_id(c["title"])
        ex = j.experiments(idea)
        if (ex["split"] == "holdout").any():
            print(f"{key}: holdout already run (exp #{int(ex[ex['split'] == 'holdout'].iloc[0]['id'])}); not repeating.")
            continue
        runs = _runs(c["grid"], closes, volume)
        wf = walk_forward(runs, folds, switch_cost_bps=40)
        n = _family_trials(j)
        res = j.log_run(idea, f"{c['dev_run'].replace('_wf_12grid', '')}_holdout", wf.net_ret, periods_per_year=DAYS,
                        split="holdout", params={"grid": list(runs), "train_days": 730, "test_days": 182,
                                                 "candidate": key, "holdout_end": str(closes.index[-1].date())},
                        gross_ret=wf.gross_ret, turnover=wf.turnover, benchmark_ret=btc.reindex(wf.net_ret.index),
                        universe="PIT top-10/20 by 30d USD volume, Binance spot", timeframe="1d",
                        cost_model=COST_MODEL, n_trials=n, trial_sharpe_std=float(wf.config_test_sharpes.std()),
                        extra_metrics={"avg_gross_exposure": float(wf.gross_exposure.mean())},
                        notes=f"Candidate {key}, single holdout pass {HOLDOUT_START} → {closes.index[-1].date()}.")
        _report(f"{key}: {c['title']} [HOLDOUT]", res, wf, btc)
        art = ROOT / j.experiment(res.experiment_id)["artifact_dir"]
        wf.folds.to_csv(art / "folds.csv", index=False)
        wf.config_test_sharpes.rename("test_span_sharpe").to_csv(art / "grid_sharpes.csv")
        mo = _monthly(wf.net_ret, btc)
        mo.to_csv(art / "monthly.csv")
        print("  monthly:", "  ".join(f"{i:%y-%m} {r.strategy:+.1%}/{r.btc:+.0%}" for i, r in mo.iterrows()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["dev", "holdout"])
    args = ap.parse_args()
    j = Journal()
    payload = pd.read_pickle(PANEL)
    closes, volume = payload["close"], payload["volume"]
    if args.phase == "dev":
        keep = closes.index < TS_HOLDOUT  # dev phase never sees the holdout
        closes, volume = closes.loc[keep], volume.loc[keep]
    btc = btc_buy_hold(closes)
    (run_dev if args.phase == "dev" else run_holdout)(j, closes, volume, btc)


if __name__ == "__main__":
    main()
