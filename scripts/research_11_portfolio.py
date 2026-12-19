#!/usr/bin/env python3
"""Ensemble of strategy sleeves, with beta hedge and leverage. Dev, then one holdout pass.

    python scripts/research_11_portfolio.py dev       # 2013-06 → 2025-10 (crypto sleeves from 2023-06)
    python scripts/research_11_portfolio.py holdout   # 2025-11-01 → latest bar, once

Declared 2026-12-11, after the equity dev results but before any equity holdout data:
  sleeves  E1 TSMOM, E2 sector momentum, E3 risk parity (walk-forward streams),
           crypto trend A and carry v2 (walk-forward streams; their holdouts were already seen).
           All as returns in excess of 3m T-bills, on the equity trading-day calendar.
  P0  equal risk: weight 1/trailing-252d vol, monthly, 5 bps on reweights
  P1  P0 on beta-hedged sleeves: equities vs SPY (5 bps, 0.25%/yr borrow),
      crypto vs BTC perp (6 bps, funding paid/earned by the short); trailing 252d beta, monthly
  P2  P1 levered to 10% vol (63d), max 3x, T-bills + 1%/yr on the borrowed part
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from research_04_walkforward import FOLDS, PANEL  # noqa: E402
from research_06_holdout import CANDIDATES, _runs  # noqa: E402
from research_08_carry_v2 import GRID as CARRY_GRID, _label as carry_label  # noqa: E402
from research_10_equities import DEV_FOLDS, IDEAS as EQ_IDEAS, TEST, TRAIN  # noqa: E402
from trading.research.candidates import universe_and_costs  # noqa: E402
from trading.research.carry import CACHE, run_carry  # noqa: E402
from trading.research.equities import TDAYS, benchmark, load_etfs, run_etf_book  # noqa: E402
from trading.research.journal import Journal  # noqa: E402
from trading.research.metrics import sharpe  # noqa: E402
from trading.research.portfolio import beta_hedge, equal_risk, lever, to_trading_days  # noqa: E402
from trading.research.walkforward import fold_dates, walk_forward  # noqa: E402

HOLDOUT = pd.Timestamp("2025-11-01", tz="UTC")
IDEA = dict(
    title="Ensemble: equities + crypto sleeves, equal risk, beta hedge, leverage",
    hypothesis="Five weakly related sleeves (3 ETF strategies, crypto trend, funding carry) combined at equal "
               "risk beat each alone; hedging beta leaves the strategy returns; leverage brings vol to 10%.",
    rationale="Declared before equity holdout. Crypto sleeves were picked after their holdouts were seen, so the "
              "crypto part of this holdout is not blind; the equity part is.",
    tags="portfolio,ensemble,hedge,leverage",
)


def _wf(runs, dev_folds, hold_folds, periods, switch):
    """Walk-forward stream over dev folds, plus holdout folds if given."""
    folds = list(dev_folds) + list(hold_folds)
    return walk_forward(runs, folds, periods_per_year=periods, switch_cost_bps=switch).net_ret


def equity_sleeves(close, rf, assets, sectors, hold_folds):
    out = {}
    for key, c in EQ_IDEAS.items():
        runs = {c["label"](p): run_etf_book(close, rf, c["build"](close, rf, assets, sectors, p)) for p in c["grid"]}
        out[key] = _wf(runs, DEV_FOLDS, hold_folds, TDAYS, 5)
    return out


def crypto_sleeves(end_cut, hold_folds):
    d = pd.read_pickle(PANEL)
    c, v = d["close"].loc[:end_cut], d["volume"].loc[:end_cut]
    perp = pd.read_pickle(CACHE)
    pc, fu = perp["perp_close"].loc[:end_cut], perp["funding"].loc[:end_cut]
    trend = _wf(_runs(CANDIDATES["A"]["grid"], c, v), FOLDS, hold_folds, 365, 40)
    univ, cost = universe_and_costs(c, v, universe_n=30)
    carry_runs = {carry_label(p): run_carry(c, pc, fu, cost, univ, p) for p in CARRY_GRID}
    carry = _wf(carry_runs, FOLDS, hold_folds, 365, 14)
    btc_ret = pc["BTC/USDT"].pct_change(fill_method=None)
    btc_fund = fu["BTC/USDT"]
    return {"crypto_trend": trend, "carry_v2": carry}, btc_ret, btc_fund


def build(phase: str):
    close, rf, assets, sectors = load_etfs(str(ROOT / "data/equities/etf_daily.pkl"))
    if phase == "dev":
        keep = close.index < HOLDOUT
        close, rf = close.loc[keep], rf.loc[keep]
        eq_hold, cr_hold, end_cut = [], [], HOLDOUT - pd.Timedelta(days=1)
    else:
        end = close.index[-1] + pd.Timedelta(days=1)
        eq_hold = fold_dates((HOLDOUT - pd.Timedelta(days=TRAIN)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"),
                             train_days=TRAIN, test_days=TEST)
        cr_hold = fold_dates("2023-11-01", end.strftime("%Y-%m-%d"))
        end_cut = close.index[-1]
    idx = close.index
    eq = equity_sleeves(close, rf, assets, sectors, eq_hold)
    cr, btc_ret, btc_fund = crypto_sleeves(end_cut, cr_hold)

    # crypto streams -> excess of T-bills (cash could sit in bills) -> trading days
    rf_cal = rf.reindex(pd.date_range(idx[0], idx[-1], freq="D", tz="UTC")).ffill() * TDAYS / 365
    sleeves = pd.DataFrame({k: s.reindex(idx) for k, s in eq.items()})
    for k, s in cr.items():
        sleeves[k] = to_trading_days(s - rf_cal.reindex(s.index).fillna(0.0), idx)
    spy = benchmark(close, rf, "spy")
    btc_x = to_trading_days(btc_ret - rf_cal.reindex(btc_ret.index).fillna(0.0), idx)
    btc_carry = to_trading_days(-btc_fund, idx).fillna(0.0)  # short perp pays when funding < 0

    p0, w0 = equal_risk(sleeves)
    hedged, betas = pd.DataFrame(index=idx), {}
    for k in sleeves:
        if k in eq:
            hedged[k], betas[k] = beta_hedge(sleeves[k], spy, cost_bps=5, carry_annual=0.0025)
        else:
            hedged[k], betas[k] = beta_hedge(sleeves[k], btc_x, cost_bps=6, bench_carry=btc_carry)
    p1, w1 = equal_risk(hedged)
    p2, lev = lever(p1, target_vol=0.10, max_lev=3.0, spread_annual=0.01)
    return dict(sleeves=sleeves, hedged=hedged, p={"P0_equal_risk": p0, "P1_hedged": p1, "P2_hedged_levered": p2},
                w=w1, lev=lev, betas=pd.DataFrame(betas), spy=spy, sixty=benchmark(close, rf, "60_40"))


def _stats(r: pd.Series) -> str:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / TDAYS
    return (f"excess {eq.iloc[-1] - 1:+7.1%} ({eq.iloc[-1] ** (1 / yrs) - 1:+5.1%}/yr) | Sharpe {sharpe(r, TDAYS):5.2f} | "
            f"vol {r.std() * np.sqrt(TDAYS):5.1%} | maxDD {(eq / eq.cummax() - 1).min():6.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["dev", "holdout"])
    args = ap.parse_args()
    j = Journal()
    idea = j.idea_id(IDEA["title"]) or j.add_idea(**IDEA, status="testing")
    ex = j.experiments(idea)
    split = "walk_forward" if args.phase == "dev" else "holdout"
    if not ex.empty and (ex["split"] == split).any():
        raise SystemExit(f"{split} already logged for the ensemble; not repeating.")
    if args.phase == "holdout" and (ex.empty or not (ex["split"] == "walk_forward").any()):
        raise SystemExit("Run `dev` first.")
    b = build(args.phase)
    start = pd.Timestamp("2013-06-01", tz="UTC") if args.phase == "dev" else HOLDOUT
    spans = [("full", start)] + ([("crypto era", pd.Timestamp("2023-06-01", tz="UTC"))] if args.phase == "dev" else [])
    for name, s0 in spans:
        print(f"\n== {args.phase.upper()} {name}: {s0.date()} → {b['spy'].index[-1].date()}")
        for k in b["sleeves"]:
            print(f"  sleeve {k:<13} {_stats(b['sleeves'][k].loc[s0:])}   hedged: Sharpe "
                  f"{sharpe(b['hedged'][k].loc[s0:].dropna(), TDAYS):5.2f}")
        for k, r in b["p"].items():
            print(f"  {k:<20} {_stats(r.loc[s0:])}")
        print(f"  {'SPY':<20} {_stats(b['spy'].loc[s0:])}")
        print(f"  {'60/40':<20} {_stats(b['sixty'].loc[s0:])}")
    sl = b["sleeves"].loc[start:]
    print("\n  sleeve correlations:\n" + sl.corr().round(2).to_string())
    print(f"  avg sleeve weights (P1): {b['w'].loc[start:].mean().round(2).to_dict()}")
    print(f"  avg leverage (P2): {b['lev'].loc[start:].mean():.2f}x, max {b['lev'].loc[start:].max():.2f}x")

    n_trials = 3
    for k, r in b["p"].items():
        r = r.loc[start:].dropna()
        res = j.log_run(idea, f"{k}_{'wf' if args.phase == 'dev' else 'holdout'}", r, periods_per_year=TDAYS,
                        split=split, params={"variant": k, "sleeves": list(b["sleeves"])},
                        benchmark_ret=b["spy"].reindex(r.index), universe="ETF + crypto sleeves", timeframe="1d",
                        cost_model="sleeve costs + 5 bps reweights + hedge/leverage costs", n_trials=n_trials,
                        notes=f"{args.phase}; returns in excess of T-bills")
        fails = [g["label"] for g in res.gates.values() if g["hard"] and not g["passed"]]
        print(f"  logged {k} as exp #{res.experiment_id}: "
              f"{'PASS all hard gates' if res.passed else 'failed: ' + '; '.join(fails)}")
    q = pd.DataFrame({k: r.loc[start:] for k, r in b["p"].items()} | {"SPY": b["spy"].loc[start:]})
    yr = q.groupby(q.index.year).apply(lambda x: (1 + x).prod() - 1)
    print("\n  by year:\n" + yr.map(lambda v: f"{v:+.1%}").to_string())


if __name__ == "__main__":
    main()
