#!/usr/bin/env python3
"""Rebalancing premium (journal idea #8): walk-forward on dev, then one holdout pass.

    python scripts/research_07_rebalancing.py dev       # test span 2023-06 → 2025-10, holdout cut off
    python scripts/research_07_rebalancing.py holdout   # 2025-11-01 → latest bar, once

Grid (declared in the journal before any backtest):
  rebalance every {1, 7, 30} days x short ratio {0.5, 0.7, 1.0}.
Long spot EW over PIT top-20 (coins with a perp), short perp drifting basket
reset each calendar quarter. See trading/research/rebalancing.py.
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
from trading.research.rebalancing import RebalParams, run_rebalancing  # noqa: E402
from trading.research.walkforward import fold_dates, walk_forward  # noqa: E402

IDEA = "Rebalancing premium: rebalanced EW long / buy-and-hold short"
TS_HOLDOUT = pd.Timestamp(HOLDOUT_START, tz="UTC")
GRID = [RebalParams(rebal_days=k, short_ratio=x) for k, x in itertools.product((1, 7, 30), (0.5, 0.7, 1.0))]
COST = "long spot: fee 10bps + ADV slippage (20-200bps/side); short perp: max(6bps, half spot); funding earned by short"
TREND_RUNS = {"dev": "trend_wf_12grid", "holdout": "trend_holdout"}


def _label(p: RebalParams) -> str:
    return f"rebal{p.rebal_days}d_short{p.short_ratio:.1f}"


def _trend_stream(j: Journal, name: str) -> pd.Series | None:
    ex = j.experiments()
    ex = ex[ex["name"] == name]
    return j.returns(int(ex.iloc[0]["id"]))["net_ret"] if not ex.empty else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["dev", "holdout"])
    args = ap.parse_args()
    j = Journal()
    idea = j.idea_id(IDEA)
    ex = j.experiments(idea)
    split = "walk_forward" if args.phase == "dev" else "holdout"
    if not ex.empty and (ex["split"] == split).any():
        raise SystemExit(f"{split} run already logged for this idea; not repeating.")
    if args.phase == "holdout" and (ex.empty or not (ex["split"] == "walk_forward").any()):
        raise SystemExit("Run `dev` first.")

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

    runs = {_label(p): run_rebalancing(closes, volume, pc, fu, p) for p in GRID}
    wf = walk_forward(runs, folds, switch_cost_bps=40)
    n_trials = int(ex["n_trials"].max()) if not ex.empty else len(GRID)
    net = wf.net_ret
    span = net.index
    res = j.log_run(
        idea, f"rebal_premium_{'wf_9grid' if args.phase == 'dev' else 'holdout'}", net, periods_per_year=DAYS,
        split=split, params={"grid": list(runs), "train_days": 730, "test_days": 182, "short_basket_reset": "quarterly",
                             "capital_multiple": 1.5, "universe": "PIT top-20 with perp"},
        gross_ret=wf.gross_ret, turnover=wf.turnover, benchmark_ret=btc.reindex(span),
        universe="PIT top-20 spot by 30d USD volume, with Binance USDT-M perp", timeframe="1d", cost_model=COST,
        n_trials=n_trials, trial_sharpe_std=float(wf.config_test_sharpes.std()),
        extra_metrics={"avg_gross_exposure": float(wf.gross_exposure.mean())},
        notes=f"{args.phase}: walk-forward over 9 pre-declared configs.",
    )
    art = ROOT / j.experiment(res.experiment_id)["artifact_dir"]
    wf.folds.to_csv(art / "folds.csv", index=False)
    wf.config_test_sharpes.rename("test_span_sharpe").to_csv(art / "grid_sharpes.csv")

    m = res.metrics
    eq = (1 + net).cumprod()
    b = btc.reindex(span)
    print(wf.folds[["test_start", "test_end", "chosen", "train_sharpe", "test_sharpe", "test_return"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\n{args.phase.upper()} {span[0].date()} → {span[-1].date()} (exp #{res.experiment_id})")
    print(f"  return {eq.iloc[-1] - 1:+.1%} | CAGR {m['cagr']:.1%} | Sharpe {m['sharpe']:.2f} | "
          f"2x cost {m.get('sharpe_2x_cost', np.nan):.2f} | maxDD {m['max_drawdown']:.1%} | vol {m['ann_vol']:.1%} | "
          f"beta {m.get('beta', np.nan):.2f} | DSR {m['dsr']:.2f} (n={n_trials})")
    print(f"  gross {wf.gross_ret.mean() * DAYS:.1%}/yr, costs {(wf.gross_ret - net).mean() * DAYS:.1%}/yr, "
          f"turnover {wf.turnover.mean() * DAYS:.1f}x/yr")
    print(f"  BTC same window: return {(1 + b).prod() - 1:+.1%}, Sharpe {sharpe(b, DAYS):.2f}")
    print("  each config over the span: " + ", ".join(f"{k} {v:.2f}" for k, v in wf.config_test_sharpes.items()))
    tr = _trend_stream(j, TREND_RUNS[args.phase])
    if tr is not None:
        both = pd.concat({"r": net, "t": tr}, axis=1).dropna()
        print(f"  correlation with trend (same window): {both['r'].corr(both['t']):.2f}")
    f = lambda x: (1 + x).prod() - 1  # noqa: E731
    q = pd.DataFrame({"strategy": net.resample("QE").apply(f), "btc": b.resample("QE").apply(f)})
    print("  quarterly:", "  ".join(f"{i.year}Q{i.quarter} {r.strategy:+.1%}/{r.btc:+.0%}" for i, r in q.iterrows()))
    fails = [g["label"] for g in res.gates.values() if g["hard"] and not g["passed"]]
    print(f"  {'PASS all hard gates' if res.passed else 'failed: ' + '; '.join(fails)}")


if __name__ == "__main__":
    main()
