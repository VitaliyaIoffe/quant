#!/usr/bin/env python3
"""
Walk-forward / holdout validation for momentum and ensemble.

Writes:
  data/research_walkforward_momentum.csv
  data/research_walkforward_ensemble.csv
  data/research_plots/walkforward_oos_equity.png
  data/research_plots/walkforward_fold_sharpe.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from trading.crypto.market import make_exchange
from trading.research import (
    build_component_signals,
    fetch_ohlcv_paginated,
    momentum_signal,
    report_to_series,
    summarize_oos_equity,
    train_test_holdout,
    walk_forward_ensemble,
    walk_forward_momentum,
)
from trading.research.plots import plot_equity_comparison


def _plot_fold_sharpes(
    mom_folds: pd.DataFrame,
    ens_folds: pd.DataFrame,
    *,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)
    axes[0].plot(mom_folds.index, mom_folds["train_sharpe"], "o-", label="train")
    axes[0].plot(mom_folds.index, mom_folds["oos_sharpe"], "s-", label="OOS")
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_title("Momentum walk-forward Sharpe by fold")
    axes[0].legend()

    axes[1].plot(ens_folds.index, ens_folds["train_sharpe"], "o-", label="train")
    axes[1].plot(ens_folds.index, ens_folds["oos_sharpe"], "s-", label="OOS")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_title("Ensemble walk-forward Sharpe by fold")
    axes[1].legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--bars", type=int, default=2000)
    parser.add_argument("--train-bars", type=int, default=500)
    parser.add_argument("--test-bars", type=int, default=168)
    parser.add_argument("--cost-bps", type=float, default=20.0)
    parser.add_argument("--plots-dir", default="data/research_plots")
    args = parser.parse_args()

    exchange = make_exchange("binance")
    ohlcv = fetch_ohlcv_paginated(
        exchange, args.symbol, args.timeframe, max_bars=args.bars
    )
    closes, volume = ohlcv["close"], ohlcv["volume"]
    Path("data").mkdir(exist_ok=True)
    plots = Path(args.plots_dir)
    plots.mkdir(parents=True, exist_ok=True)

    print("=== Holdout 70/30 · fixed momentum L48 ===")
    mom48 = momentum_signal(closes, 48)
    hold = train_test_holdout(closes, mom48, train_frac=0.7, cost_bps=args.cost_bps)
    print("IS ", report_to_series("momentum_IS", hold["is_report"]))
    print("OOS", report_to_series("momentum_OOS", hold["oos_report"]))

    print("\n=== Walk-forward momentum (tune lookback on train) ===")
    mom_folds, mom_eq = walk_forward_momentum(
        closes,
        train_bars=args.train_bars,
        test_bars=args.test_bars,
        cost_bps=args.cost_bps,
    )
    mom_folds.to_csv("data/research_walkforward_momentum.csv", index=False)
    print(mom_folds.to_string(index=False))
    mom_oos = summarize_oos_equity(mom_eq)
    print("\nStitched momentum OOS:")
    print(report_to_series("momentum_WF_OOS", mom_oos))

    print("\n=== Walk-forward ensemble (tune weights on train) ===")
    ens_folds, ens_eq = walk_forward_ensemble(
        closes,
        volume,
        train_bars=args.train_bars,
        test_bars=args.test_bars,
        cost_bps=args.cost_bps,
    )
    ens_folds.to_csv("data/research_walkforward_ensemble.csv", index=False)
    print(ens_folds.to_string(index=False))
    ens_oos = summarize_oos_equity(ens_eq)
    print("\nStitched ensemble OOS:")
    print(report_to_series("ensemble_WF_OOS", ens_oos))

    # Baseline buy&hold on the same OOS span as momentum WF equity
    bh = closes.reindex(mom_eq.index).dropna()
    bh_eq = bh / float(bh.iloc[0])

    plot_equity_comparison(
        {
            "momentum_WF_OOS": mom_eq,
            "ensemble_WF_OOS": ens_eq.reindex(mom_eq.index).ffill(),
            "buy&hold": bh_eq,
        },
        out_path=plots / "walkforward_oos_equity.png",
        title=f"Walk-forward OOS equity · {args.symbol}",
    )
    _plot_fold_sharpes(
        mom_folds, ens_folds, out_path=plots / "walkforward_fold_sharpe.png"
    )

    summary = pd.DataFrame(
        [
            report_to_series("momentum_holdout_IS", hold["is_report"]),
            report_to_series("momentum_holdout_OOS", hold["oos_report"]),
            report_to_series("momentum_WF_OOS", mom_oos),
            report_to_series("ensemble_WF_OOS", ens_oos),
        ]
    )
    summary.to_csv("data/research_walkforward_summary.csv")
    print("\n=== Summary ===")
    print(summary.to_string())
    print(f"\nPlots: {plots}/walkforward_*.png")


if __name__ == "__main__":
    main()
