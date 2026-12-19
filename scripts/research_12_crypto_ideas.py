#!/usr/bin/env python3
"""Three more crypto ideas on perps: dev walk-forward, then one holdout pass (each idea passing the dev bar).

    python scripts/research_12_fetch_hourly.py         # hourly BTC perp bars + funding (idea I)
    python scripts/research_12_crypto_ideas.py dev
    python scripts/research_12_crypto_ideas.py holdout
    python scripts/research_12_crypto_ideas.py rank    # every crypto idea in the journal, dev vs holdout

Declared 2026-12-12 before running:
  G  BTC/ETH trend long/short on perps: assets {BTC, BTC+ETH} x lookbacks {(20,60,120),(30,90,180),(60,120)};
     per-asset target vol 25%, gross <= 1, daily, 5% buffer, 6 bps per side; 6 configs
  H  short-term reversal, dollar-neutral perps: lookback=holding {1,3,7}d x universe {20,30}, quintiles;
     perp costs max(6 bps, half the spot ADV cost); 6 configs
  I  BTC time-of-day, long perp only during fixed UTC hours: start {20,21,22} x length {1,2}h, 6 bps per side;
     6 configs. Hours chosen from the published intraday-seasonality result (late-evening UTC).
  Holdout bar: dev net Sharpe >= 0.5 and Sharpe at 2x costs >= 0.25.
Caveat: chosen knowing the holdout was a bear market (G can short). For I, hourly means over the
full sample (holdout included) were looked at before the run. Forward paper is the clean test.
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
from trading.research.perp_ideas import (  # noqa: E402
    HourParams, MajorsTrendParams, ReversalParams, run_hours, run_majors_trend, run_reversal,
)
from trading.research.walkforward import fold_dates, walk_forward  # noqa: E402

TS_HOLDOUT = pd.Timestamp(HOLDOUT_START, tz="UTC")
COST = "perps: G/I 6 bps per side; H max(6bps, half spot ADV cost); funding paid by longs / earned by shorts"
CAVEAT = "Chosen knowing the holdout was a bear market: holdout not blind for this idea."
HOURLY = ROOT / "data" / "intraday" / "btc_perp_1h.pkl"
_H: dict = {}


def _hours(closes, volume, pc, fu, p):
    r = run_hours(_H["close"], _H["funding"], p)
    idx = closes.index
    return type(r)(r.net_ret.reindex(idx).fillna(0.0), r.gross_ret.reindex(idx).fillna(0.0),
                   r.turnover.reindex(idx).fillna(0.0), r.weights.reindex(idx).fillna(0.0),
                   r.gross_exposure.reindex(idx).fillna(0.0))


IDEAS = {
    "G": dict(
        title="BTC/ETH trend long/short on perps",
        hypothesis="Most of the trend edge is BTC itself (BTC-only 1.47 vs per-coin filter 1.06). Trade only "
                   "the majors' perps, long in uptrends and short in downtrends, so falls also pay.",
        tags="trend,long-short,perps,majors,bear",
        grid=[MajorsTrendParams(assets=a, lookbacks=lb) for a, lb in itertools.product(
            (("BTC/USDT",), ("BTC/USDT", "ETH/USDT")), ((20, 60, 120), (30, 90, 180), (60, 120)))],
        label=lambda p: f"majTrend_{'+'.join(x.split('/')[0] for x in p.assets)}_lb{'-'.join(map(str, p.lookbacks))}",
        run=lambda c, v, pc, fu, p: run_majors_trend(pc.reindex(c.index), fu.reindex(c.index), p),
    ),
    "H": dict(
        title="Short-term reversal long/short on perps",
        hypothesis="Coins that fell most over the last days bounce and the biggest winners give back "
                   "(liquidity provision / overreaction). Dollar-neutral, so market direction matters little.",
        tags="reversal,long-short,perps,market-neutral,bear",
        grid=[ReversalParams(lookback=lb, universe_n=un) for lb, un in itertools.product((1, 3, 7), (20, 30))],
        label=lambda p: f"rev_{p.lookback}d_top{p.universe_n}",
        run=run_reversal,
    ),
    "I": dict(
        title="BTC time-of-day (late-evening UTC hours)",
        hypothesis="BTC's return is concentrated in a few late-evening UTC hours (published intraday "
                   "seasonality); holding only then keeps the drift with a fraction of the risk.",
        tags="seasonality,intraday,btc,perps",
        grid=[HourParams(start_hour=s, n_hours=n) for s, n in itertools.product((20, 21, 22), (1, 2))],
        label=lambda p: f"hours_{p.start_hour:02d}+{p.n_hours}",
        run=_hours,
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
    h = pd.read_pickle(HOURLY)
    _H["close"], _H["funding"] = h["close"], h["funding"]
    if args.phase == "dev":
        _H["close"] = _H["close"][_H["close"].index < TS_HOLDOUT]
        _H["funding"] = _H["funding"][_H["funding"].index <= TS_HOLDOUT]
    btc = btc_buy_hold(closes)
    for key in ([args.only] if args.only else IDEAS):
        run_idea(j, key, args.phase, closes, volume, pc, fu, folds, btc)


if __name__ == "__main__":
    main()
