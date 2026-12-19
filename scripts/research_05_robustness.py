#!/usr/bin/env python3
"""Robustness checks on real data: lookahead, transaction costs, overfitting.

    python scripts/research_05_robustness.py            # trend (+ carry if perp data exists)

Nothing here is logged as a journal trial: these are diagnostics of runs that
already exist, not new strategies. Results go to data/robustness/.

1. Lookahead
   a) truncation: recompute universe, costs and weights on data cut at date T.
      Every weight up to T must equal the full-history weight. Any difference
      means a calculation used data after T.
   b) timing: same weights traded 1 day later (should degrade a little) and
      a deliberately cheating version that earns the same-day return (shows
      what a lookahead bug would look like).
2. Costs: Sharpe with costs x0, x1, x2, x3, x5, flat TWSQ costs (36 bps), and
   the break-even multiple where Sharpe hits 0.5 and 0.
3. Overfitting
   a) PBO (probability of backtest overfitting, Bailey et al. CSCV, 16 blocks):
      how often the best in-sample config ranks below median out-of-sample.
   b) placebo: same exposure path in shuffled weekly blocks on an equal-weight
      basket of the same universe. Tests whether the *timing* adds anything
      beyond average exposure to a rising market.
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

from research_04_walkforward import (  # noqa: E402
    FOLDS, HOLDOUT_START, PANEL, TREND_GRID, WF_START, _carry_grid, _label,
)
from trading.research.candidates import (  # noqa: E402
    DAYS, PanelRun, run_weights, trend_weights, universe_and_costs,
)
from trading.research.metrics import sharpe  # noqa: E402

OUT = ROOT / "data" / "robustness"
TEST_START = FOLDS[0][1]
TS_HOLDOUT = pd.Timestamp(HOLDOUT_START, tz="UTC")


def _span(s, start=TEST_START, end=TS_HOLDOUT):
    return s.loc[(s.index >= start) & (s.index < end)]


def _sr(s) -> float:
    return sharpe(_span(s), DAYS)


# --------------------------------------------------------------------------- lookahead
def truncation_check(closes, volume, dates) -> pd.DataFrame:
    rows = []
    for p in TREND_GRID:
        univ, cost = universe_and_costs(closes, volume, universe_n=p.universe_n)
        full = trend_weights(closes, univ, p)
        for d in dates:
            c, v = closes.loc[:d], volume.loc[:d]
            u_t, cost_t = universe_and_costs(c, v, universe_n=p.universe_n)
            w_t = trend_weights(c, u_t, p)
            rows.append({
                "strategy": "trend", "config": _label(p), "cut": d.date(),
                "max_weight_diff": float((w_t - full.loc[:d]).abs().max().max()),
                "max_cost_diff_bps": float((cost_t - cost.loc[:d]).abs().max().max()),
                "universe_mismatches": int((u_t != univ.loc[:d]).sum().sum()),
            })
    return pd.DataFrame(rows)


def carry_truncation_check(closes, volume, perp, dates) -> pd.DataFrame:
    from trading.research.carry import run_carry
    rows = []
    univ, cost = universe_and_costs(closes, volume, universe_n=30)
    for p in _carry_grid():
        full = run_carry(closes, perp["perp_close"], perp["funding"], cost, univ, p).weights
        for d in dates:
            c, v = closes.loc[:d], volume.loc[:d]
            u_t, cost_t = universe_and_costs(c, v, universe_n=30)
            w_t = run_carry(c, perp["perp_close"].loc[:d], perp["funding"].loc[:d], cost_t, u_t, p).weights
            rows.append({
                "strategy": "carry", "config": _label(p), "cut": d.date(),
                "max_weight_diff": float((w_t - full.loc[:d]).abs().max().max()),
                "max_cost_diff_bps": 0.0, "universe_mismatches": 0,
            })
    return pd.DataFrame(rows)


def timing_check(closes, weights, cost) -> dict:
    asset_ret = closes.pct_change(fill_method=None).fillna(0.0)
    normal = run_weights(closes, weights, cost).net_ret
    late = run_weights(closes, weights.shift(1).fillna(0.0), cost).net_ret
    # cheat: position decided at close t earns the return *into* close t
    cheat = weights.reindex_like(closes).fillna(0.0).mul(asset_ret).sum(axis=1)
    return {"normal": _sr(normal), "1_day_late": _sr(late), "cheat_same_bar": _sr(cheat)}


# --------------------------------------------------------------------------- costs
def cost_sweep(closes, weights, cost) -> dict:
    out = {}
    for k in (0, 1, 2, 3, 5):
        out[f"x{k}"] = _sr(run_weights(closes, weights, cost * k).net_ret)
    flat = cost.where(cost.isna(), 36.0)
    out["flat_36bps"] = _sr(run_weights(closes, weights, flat).net_ret)
    # break-even multiples by bisection-free scan
    ks = np.linspace(0, 20, 201)
    srs = np.array([_sr(run_weights(closes, weights, cost * k).net_ret) for k in ks])
    for target in (0.5, 0.0):
        below = np.where(srs < target)[0]
        out[f"break_even_x_for_{target}"] = float(ks[below[0]]) if len(below) else float("inf")
    run = run_weights(closes, weights, cost)
    turn = _span(run.turnover)
    drag = _span(run.gross_ret - run.net_ret)
    out["annual_turnover"] = float(turn.mean() * DAYS)
    out["avg_cost_bps_per_side"] = float(drag.sum() / turn.sum() * 1e4) if turn.sum() > 0 else 0.0
    out["annual_cost_drag"] = float(drag.mean() * DAYS)
    out["annual_gross_return"] = float(_span(run.gross_ret).mean() * DAYS)
    return out


# --------------------------------------------------------------------------- overfitting
def pbo_cscv(rets: pd.DataFrame, n_blocks: int = 16) -> dict:
    """Bailey, Borwein, López de Prado & Zhu (2015)."""
    m = rets.to_numpy()
    blocks = np.array_split(np.arange(len(m)), n_blocks)
    n_cfg = m.shape[1]
    logits, oos_ranks, perf_deg = [], [], []
    for is_idx in itertools.combinations(range(n_blocks), n_blocks // 2):
        is_rows = np.concatenate([blocks[i] for i in is_idx])
        oos_rows = np.concatenate([blocks[i] for i in range(n_blocks) if i not in is_idx])
        sr_is = m[is_rows].mean(0) / m[is_rows].std(0, ddof=1)
        sr_oos = m[oos_rows].mean(0) / m[oos_rows].std(0, ddof=1)
        best = int(np.argmax(sr_is))
        w = (np.argsort(np.argsort(sr_oos))[best] + 1) / (n_cfg + 1)  # relative OOS rank, (0,1)
        logits.append(np.log(w / (1 - w)))
        oos_ranks.append(w)
        perf_deg.append((sr_is[best] * np.sqrt(DAYS), sr_oos[best] * np.sqrt(DAYS)))
    logits = np.array(logits)
    deg = np.array(perf_deg)
    return {
        "pbo": float((logits <= 0).mean()),
        "median_oos_rank_of_is_best": float(np.median(oos_ranks)),
        "n_splits": len(logits),
        "is_best_sharpe_mean": float(deg[:, 0].mean()),
        "same_config_oos_sharpe_mean": float(deg[:, 1].mean()),
        "prob_oos_sharpe_below_0": float((deg[:, 1] < 0).mean()),
        "prob_oos_sharpe_below_0.5": float((deg[:, 1] < 0.5).mean()),
    }


def placebo(closes, weights, univ, cost, n: int = 500, block: int = 7, seed: int = 7) -> dict:
    """Keep the strategy's daily gross exposure, shuffle it in weekly blocks,
    invest it in an equal-weight basket of the same PIT universe."""
    rng = np.random.default_rng(seed)
    span = (closes.index >= TEST_START) & (closes.index < TS_HOLDOUT)
    exposure = weights.sum(axis=1)[span].to_numpy()
    u = univ.loc[span].astype(float)
    ew = u.div(u.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    c_span, cost_span = closes.loc[span], cost.loc[span]
    actual = sharpe(run_weights(c_span, weights.loc[span], cost_span).net_ret, DAYS)
    same_timing = sharpe(run_weights(c_span, ew.mul(exposure, axis=0), cost_span).net_ret, DAYS)
    blocks = [exposure[i:i + block] for i in range(0, len(exposure), block)]
    sims = []
    for _ in range(n):
        order = rng.permutation(len(blocks))
        e = np.concatenate([blocks[i] for i in order])
        sims.append(sharpe(run_weights(c_span, ew.mul(e, axis=0), cost_span).net_ret, DAYS))
    sims = np.array(sims)
    return {
        "actual_sharpe": actual,
        "ew_basket_same_timing": same_timing,
        "placebo_mean": float(sims.mean()),
        "placebo_p95": float(np.percentile(sims, 95)),
        "p_value_timing": float((sims >= same_timing).mean()),
        "p_value_strategy": float((sims >= actual).mean()),
        "n": n,
    }


def stitched_weights(runs: dict[str, PanelRun], folds: pd.DataFrame, index) -> pd.DataFrame:
    """The walk-forward book: each fold's chosen config, over its test window."""
    cols = next(iter(runs.values())).weights.columns
    out = pd.DataFrame(0.0, index=index, columns=cols)
    for _, f in folds.iterrows():
        s, e = pd.Timestamp(f["test_start"], tz="UTC"), pd.Timestamp(f["test_end"], tz="UTC")
        # weights decided the day before the window opens set the first day's position
        m = (index >= s - pd.Timedelta(days=1)) & (index < e - pd.Timedelta(days=1))
        out.loc[m] = runs[f["chosen"]].weights.loc[m]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--placebo-n", type=int, default=500)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from trading.research.walkforward import walk_forward

    payload = pd.read_pickle(PANEL)
    closes, volume = payload["close"], payload["volume"]
    dev = closes.index < TS_HOLDOUT
    closes, volume = closes.loc[dev], volume.loc[dev]  # holdout never loaded below this line
    print(f"Panel {closes.index[0].date()} → {closes.index[-1].date()} (holdout dropped), "
          f"test span {TEST_START.date()} → {TS_HOLDOUT.date()}\n")

    # ---- 1a truncation
    cuts = [pd.Timestamp(d, tz="UTC") for d in ("2022-03-15", "2023-06-01", "2023-12-31", "2024-09-10", "2025-06-30")]
    trunc = truncation_check(closes, volume, cuts)
    perp = None
    from trading.research.carry import CACHE
    if CACHE.exists():
        perp = pd.read_pickle(CACHE)
        trunc = pd.concat([trunc, carry_truncation_check(closes, volume, perp, cuts)], ignore_index=True)
    trunc.to_csv(OUT / "lookahead_truncation.csv", index=False)
    print("1a. LOOKAHEAD — truncation test (weights recomputed on data cut at T vs full history)")
    print(trunc.groupby("strategy")[["max_weight_diff", "max_cost_diff_bps", "universe_mismatches"]].max()
          .to_string(float_format=lambda x: f"{x:.2e}"))
    print(f"   {len(trunc)} (config, cut) pairs; any non-zero value = lookahead\n")

    # walk-forward book (trend)
    runs, costs, univs = {}, {}, {}
    for p in TREND_GRID:
        univ, cost = universe_and_costs(closes, volume, universe_n=p.universe_n)
        lab = _label(p)
        runs[lab] = run_weights(closes, trend_weights(closes, univ, p), cost)
        costs[lab], univs[lab] = cost, univ
    wf = walk_forward(runs, FOLDS, switch_cost_bps=40)
    w_wf = stitched_weights(runs, wf.folds, closes.index)
    cost20, univ20 = costs[_label(TREND_GRID[1])], univs[_label(TREND_GRID[1])]
    assert TREND_GRID[1].universe_n == 20
    # top-20 cost table covers every name a top-10 config can hold
    print(f"   stitched walk-forward book Sharpe {_sr(run_weights(closes, w_wf, cost20).net_ret):.2f} "
          f"(logged run, incl. switch costs: {sharpe(wf.net_ret, DAYS):.2f})\n")

    # ---- 1b timing
    tim = timing_check(closes, w_wf, cost20)
    print("1b. LOOKAHEAD — timing (walk-forward trend book, test span)")
    for k, v in tim.items():
        print(f"   {k:<16} Sharpe {v:5.2f}")
    print()

    # ---- 2 costs
    cs = cost_sweep(closes, w_wf, cost20)
    print("2. TRANSACTION COSTS (walk-forward trend book, test span)")
    print(f"   model: 10 bps fee + slippage scaled by 30d USD volume, 20–200 bps per side; "
          f"avg actually paid {cs['avg_cost_bps_per_side']:.0f} bps/side")
    print(f"   turnover {cs['annual_turnover']:.1f}x/yr | gross return {cs['annual_gross_return']:.1%}/yr | "
          f"cost drag {cs['annual_cost_drag']:.1%}/yr")
    print("   Sharpe at cost multiple: " + "  ".join(f"{k}={cs[k]:.2f}" for k in ("x0", "x1", "x2", "x3", "x5")))
    print(f"   flat 36 bps/side (TWSQ default 26 fee + 10 slip): {cs['flat_36bps']:.2f}")
    print(f"   costs can rise {cs['break_even_x_for_0.5']:.1f}x before Sharpe < 0.5, "
          f"{cs['break_even_x_for_0.0']:.1f}x before < 0\n")

    carry_cs = None
    if perp is not None:
        from trading.research.carry import run_carry
        univ30, cost30 = universe_and_costs(closes, volume, universe_n=30)
        p = _carry_grid()[4]
        out = {}
        for k in (0, 0.5, 1, 2):
            r = run_carry(closes, perp["perp_close"], perp["funding"], cost30 * k, univ30, p)
            out[f"x{k}"] = _sr(r.net_ret)
        r = run_carry(closes, perp["perp_close"], perp["funding"], cost30, univ30, p)
        out["gross_apr"] = float(_span(r.gross_ret).mean() * DAYS)
        out["cost_apr"] = float(_span(r.gross_ret - r.net_ret).mean() * DAYS)
        carry_cs = out
        print(f"   carry ({_label(p)}): Sharpe " + "  ".join(f"{k}={v:.2f}" for k, v in out.items() if k.startswith("x"))
              + f" | gross {out['gross_apr']:.1%}/yr, costs {out['cost_apr']:.1%}/yr\n")

    # ---- 3a PBO on the whole dev span (after warm-up)
    mat = pd.DataFrame({k: r.net_ret for k, r in runs.items()})
    mat = mat.loc[mat.index >= pd.Timestamp(WF_START, tz="UTC")]
    pbo = pbo_cscv(mat)
    print("3a. OVERFITTING — PBO via CSCV (12 trend configs, 2021-06 → 2025-10, 12,870 splits)")
    print(f"   PBO {pbo['pbo']:.0%} (share of splits where the in-sample best is below median OOS; <50% is good, "
          f"<20% strong)")
    print(f"   in-sample best Sharpe {pbo['is_best_sharpe_mean']:.2f} → same config OOS "
          f"{pbo['same_config_oos_sharpe_mean']:.2f}; P(OOS<0) {pbo['prob_oos_sharpe_below_0']:.0%}, "
          f"P(OOS<0.5) {pbo['prob_oos_sharpe_below_0.5']:.0%}\n")

    # ---- 3b placebo
    pl = placebo(closes, w_wf, univ20, cost20, n=args.placebo_n)
    print(f"3b. OVERFITTING / BETA — placebo ({pl['n']} weekly-block shuffles of the exposure path, EW basket)")
    print(f"   strategy {pl['actual_sharpe']:.2f} | EW basket with the strategy's timing {pl['ew_basket_same_timing']:.2f} "
          f"| random timing mean {pl['placebo_mean']:.2f}, 95th pct {pl['placebo_p95']:.2f}")
    print(f"   p-value timing {pl['p_value_timing']:.3f} | p-value full strategy {pl['p_value_strategy']:.3f}")

    summary = {"timing": tim, "costs_trend": cs, "costs_carry": carry_cs, "pbo": pbo, "placebo": pl,
               "truncation_max_weight_diff": float(trunc["max_weight_diff"].max())}
    pd.Series(summary).to_json(OUT / "summary.json", indent=2, default_handler=str)
    print(f"\nSaved {OUT.relative_to(ROOT)}/summary.json and lookahead_truncation.csv")


if __name__ == "__main__":
    main()
