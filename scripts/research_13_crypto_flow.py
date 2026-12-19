#!/usr/bin/env python3
"""Momentum, order-flow, positioning and on-chain crypto ideas: dev walk-forward, then one holdout pass.

    python scripts/research_13_fetch_flow.py          # taker volumes, Binance metrics, CoinMetrics on-chain
    python scripts/research_13_crypto_flow.py dev
    python scripts/research_13_crypto_flow.py holdout

Declared 2026-12-12 before running:
  J  short-term XS momentum on perps: lookback=hold {3,7,14}d x universe {20,30}, quintiles; 6 configs
  K  taker order flow XS: excess taker-buy share, lookback=hold {3,7}d x universe {20,30}; 4 configs
  L  BTC/ETH positioning: {retail_fade, top_follow} x z-window {30,90} x assets {BTC, BTC+ETH}; 8 configs
  M  BTC on-chain: {netflow7, netflow30, mvrv} x {long/short, long/flat}; 6 configs
  Costs: J/K perps max(6 bps, half spot ADV cost) per side; L/M 6 bps per side; funding charged.
  Holdout bar: dev net Sharpe >= 0.5 and Sharpe at 2x costs >= 0.25.
Caveat: J is the mirror of H, chosen after H's dev result (and weekly XS momentum #3 was negative
in-sample). All ideas were chosen knowing the holdout was a bear market. Forward paper is the clean test.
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
from trading.research.flow_ideas import (  # noqa: E402
    FlowParams, MomentumParams, SignalParams, run_signal_book, run_st_momentum, run_taker_flow,
)
from trading.research.walkforward import fold_dates, walk_forward  # noqa: E402

TS_HOLDOUT = pd.Timestamp(HOLDOUT_START, tz="UTC")
COST = "perps: J/K max(6bps, half spot ADV cost); L/M 6 bps per side; funding paid by longs / earned by shorts"
CAVEAT = "Chosen knowing the holdout was a bear market: holdout not blind for this idea."
FLOW = ROOT / "data" / "flow"
_D: dict = {}
BOTH = ("BTC/USDT", "ETH/USDT")

IDEAS = {
    "J": dict(
        title="Short-term momentum long/short on perps",
        hypothesis="Short-horizon winners keep winning in crypto (weekly momentum literature; mirror of the "
                   "failed reversal idea H, whose gross loss was -27.5%/yr).",
        tags="momentum,long-short,perps,market-neutral",
        grid=[MomentumParams(lookback=lb, universe_n=un) for lb, un in itertools.product((3, 7, 14), (20, 30))],
        label=lambda p: f"stMom_{p.lookback}d_top{p.universe_n}",
        run=run_st_momentum,
    ),
    "K": dict(
        title="Taker order-flow long/short on perps",
        hypothesis="Coins with unusually aggressive taker buying are being accumulated and keep rising; "
                   "unusual taker selling precedes further falls.",
        tags="order-flow,long-short,perps,market-neutral",
        grid=[FlowParams(lookback=lb, universe_n=un) for lb, un in itertools.product((3, 7), (20, 30))],
        label=lambda p: f"flow_{p.lookback}d_top{p.universe_n}",
        run=lambda c, v, pc, fu, p: run_taker_flow(c, v, pc, fu, _D["taker_buy"], _D["quote_vol"], p),
    ),
    "L": dict(
        title="BTC/ETH positioning: fade retail, follow top traders",
        hypothesis="When retail accounts are crowded long, the majors underperform (squeezes, liquidations); "
                   "top traders' positioning carries information.",
        tags="positioning,open-interest,perps,majors,bear",
        grid=[SignalParams(kind=k, window=w, assets=a) for k, w, a in itertools.product(
            ("retail_fade", "top_follow"), (30, 90), (("BTC/USDT",), BOTH))],
        label=lambda p: f"{p.kind}_z{p.window}_{'+'.join(x.split('/')[0] for x in p.assets)}",
        run=lambda c, v, pc, fu, p: run_signal_book(pc.reindex(c.index), fu.reindex(c.index), _D, p),
    ),
    "M": dict(
        title="BTC on-chain: exchange netflow and MVRV",
        hypothesis="Coins leaving exchanges (accumulation) and low MVRV (price near holders' cost basis) "
                   "precede BTC gains; inflows and high MVRV precede falls.",
        tags="on-chain,btc,perps,bear",
        grid=[SignalParams(kind=k, long_only=lo) for k, lo in itertools.product(
            ("netflow7", "netflow30", "mvrv"), (False, True))],
        label=lambda p: f"btc_{p.kind}_{'lf' if p.long_only else 'ls'}",
        run=lambda c, v, pc, fu, p: run_signal_book(pc.reindex(c.index), fu.reindex(c.index), _D, p),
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
    for f in ("taker", "metrics", "onchain"):
        _D.update(pd.read_pickle(FLOW / f"{f}.pkl"))
    if args.phase == "dev":
        for k in list(_D):
            _D[k] = _D[k][_D[k].index < TS_HOLDOUT]
    btc = btc_buy_hold(closes)
    for key in ([args.only] if args.only else IDEAS):
        run_idea(j, key, args.phase, closes, volume, pc, fu, folds, btc)


if __name__ == "__main__":
    main()
