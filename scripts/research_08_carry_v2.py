#!/usr/bin/env python3
"""Funding carry v2: same trade as carry v1, maker execution, longer signals.

    python scripts/research_08_carry_v2.py dev       # walk-forward 2023-06 → 2025-10
    python scripts/research_08_carry_v2.py holdout   # 2025-11-01 → latest bar, once

Declared 2026-12-06 before running:
  costs per side: spot 10 bps (7.5 maker fee with BNB + 2.5 adverse fill), perp 4 bps (2 maker + 2)
  grid: funding lookback {7, 14, 30} d x entry {5%, 10%, 20%} APR, exit = entry / 2
  n_trials starts at 9 (carry v1's grid) + 9.
Maker fills are assumed, not guaranteed: paper trading must confirm them.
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

from research_04_walkforward import CARRY_IDEA, FOLDS, HOLDOUT_START, PANEL  # noqa: E402
from trading.research.candidates import DAYS, btc_buy_hold, universe_and_costs  # noqa: E402
from trading.research.carry import CACHE, CarryParams, run_carry  # noqa: E402
from trading.research.journal import Journal  # noqa: E402
from trading.research.metrics import sharpe  # noqa: E402
from trading.research.walkforward import fold_dates, walk_forward  # noqa: E402

IDEA = dict(
    title="Funding carry v2: maker execution",
    hypothesis="Carry v1 earned ~6 Sharpe before costs but costs (~45 bps per pair side) ate it. With maker "
               "orders (spot 10 bps, perp 4 bps per side) and slower signals, the funding should survive costs.",
    rationale="Only idea that failed purely on costs. Risk: maker fills are assumed; funding dries up in bear markets.",
    tags="carry,funding,perps,market-neutral,execution",
)
TS_HOLDOUT = pd.Timestamp(HOLDOUT_START, tz="UTC")
GRID = [CarryParams(lookback_days=lb, enter_apr=e, exit_apr=e / 2, spot_cost_fixed_bps=10.0, perp_cost_fixed_bps=4.0)
        for lb, e in itertools.product((7, 14, 30), (0.05, 0.10, 0.20))]
COST = "maker: spot 10 bps/side, perp 4 bps/side (fixed); funding from Binance prints"


def _label(p: CarryParams) -> str:
    return f"fund{p.lookback_days}d_enter{p.enter_apr:.0%}"


def _funding_apr(fu: pd.DataFrame, univ: pd.DataFrame, span) -> pd.Series:
    """Average annualised funding across the top-30 universe, per quarter."""
    f = fu.reindex(univ.index).where(univ)
    f = f.loc[(f.index >= span[0]) & (f.index <= span[-1])].mean(axis=1) * DAYS
    return f.resample("QE").mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["dev", "holdout"])
    args = ap.parse_args()
    j = Journal()
    idea = j.idea_id(IDEA["title"]) or j.add_idea(**IDEA, status="testing")
    ex = j.experiments(idea)
    split = "walk_forward" if args.phase == "dev" else "holdout"
    if not ex.empty and (ex["split"] == split).any():
        raise SystemExit(f"{split} run already logged for this idea; not repeating.")
    if args.phase == "holdout" and (ex.empty or not (ex["split"] == "walk_forward").any()):
        raise SystemExit("Run `dev` first.")
    v1 = j.experiments(j.idea_id(CARRY_IDEA["title"]))
    n_trials = int(ex["n_trials"].max()) if not ex.empty else int(v1["n_trials"].max()) + len(GRID)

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
    univ, cost = universe_and_costs(closes, volume, universe_n=30)

    runs = {_label(p): run_carry(closes, pc, fu, cost, univ, p) for p in GRID}
    wf = walk_forward(runs, folds, switch_cost_bps=14)  # one maker round on both legs
    net, span = wf.net_ret, wf.net_ret.index
    res = j.log_run(
        idea, f"carry_v2_{'wf_9grid' if args.phase == 'dev' else 'holdout'}", net, periods_per_year=DAYS, split=split,
        params={"grid": list(runs), "train_days": 730, "test_days": 182, "capital_multiple": 1.5,
                "spot_cost_bps": 10, "perp_cost_bps": 4},
        gross_ret=wf.gross_ret, turnover=wf.turnover, benchmark_ret=btc.reindex(span),
        universe="PIT top-30 spot with a Binance USDT-M perp", timeframe="1d", cost_model=COST,
        n_trials=n_trials, trial_sharpe_std=float(wf.config_test_sharpes.std()),
        extra_metrics={"avg_gross_exposure": float(wf.gross_exposure.mean())},
        notes=f"{args.phase}: walk-forward over 9 pre-declared configs, maker costs.",
    )
    art = ROOT / j.experiment(res.experiment_id)["artifact_dir"]
    wf.folds.to_csv(art / "folds.csv", index=False)
    wf.config_test_sharpes.rename("test_span_sharpe").to_csv(art / "grid_sharpes.csv")

    m = res.metrics
    b = btc.reindex(span)
    print(wf.folds[["test_start", "test_end", "chosen", "train_sharpe", "test_sharpe", "test_return"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\n{args.phase.upper()} {span[0].date()} → {span[-1].date()} (exp #{res.experiment_id})")
    print(f"  return {(1 + net).prod() - 1:+.1%} | CAGR {m['cagr']:.1%} | Sharpe {m['sharpe']:.2f} | "
          f"2x cost {m.get('sharpe_2x_cost', np.nan):.2f} | maxDD {m['max_drawdown']:.1%} | vol {m['ann_vol']:.1%} | "
          f"beta {m.get('beta', np.nan):.2f} | DSR {m['dsr']:.2f} (n={n_trials})")
    print(f"  gross {wf.gross_ret.mean() * DAYS:.1%}/yr, costs {(wf.gross_ret - net).mean() * DAYS:.1%}/yr, "
          f"turnover {wf.turnover.mean() * DAYS:.1f}x/yr, avg exposure {wf.gross_exposure.mean():.0%}, "
          f"days invested {(wf.gross_exposure > 0).mean():.0%}")
    print(f"  BTC same window: return {(1 + b).prod() - 1:+.1%}, Sharpe {sharpe(b, DAYS):.2f}")
    print("  each config over the span: " + ", ".join(f"{k} {v:.2f}" for k, v in wf.config_test_sharpes.items()))
    f = lambda x: (1 + x).prod() - 1  # noqa: E731
    q = net.resample("QE").apply(f)
    fa = _funding_apr(fu, univ, span)
    print("  quarterly return / avg top-30 funding APR: "
          + "  ".join(f"{i.year}Q{i.quarter} {q[i]:+.1%}/{fa.get(i, np.nan):.0%}" for i in q.index))
    fails = [g["label"] for g in res.gates.values() if g["hard"] and not g["passed"]]
    print(f"  {'PASS all hard gates' if res.passed else 'failed: ' + '; '.join(fails)}")


if __name__ == "__main__":
    main()
