#!/usr/bin/env python3
"""
Build a class-ready HTML metrics report for momentum + ensemble (+ buy&hold).

Output:
  data/reports/stat_arb_crypto_report.html
  data/reports/metrics.csv
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from trading.crypto.market import make_exchange
from trading.research import (
    build_component_signals,
    combine_signals,
    fetch_ohlcv_paginated,
    momentum_signal,
    report_to_series,
    summarize_oos_equity,
    train_test_holdout,
    unconstrained_backtest,
    walk_forward_ensemble,
    walk_forward_momentum,
)
from trading.research.plots import plot_equity_comparison
from trading.research.report import reports_to_metrics_frame, write_class_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--bars", type=int, default=2000)
    parser.add_argument("--cost-bps", type=float, default=20.0)
    parser.add_argument("--train-bars", type=int, default=500)
    parser.add_argument("--test-bars", type=int, default=168)
    parser.add_argument("--out-dir", default="data/reports")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = out_dir / "assets"
    assets.mkdir(exist_ok=True)

    exchange = make_exchange("binance")
    ohlcv = fetch_ohlcv_paginated(
        exchange, args.symbol, args.timeframe, max_bars=args.bars
    )
    closes, volume = ohlcv["close"], ohlcv["volume"]

    mom = momentum_signal(closes, 48)
    components = build_component_signals(closes, volume)
    ens = combine_signals(
        {
            "momentum": components["momentum"],
            "quiet_burst": components["quiet_burst"],
            "reversal": components["reversal"],
        },
        weights={"momentum": 0.75, "quiet_burst": 0.25, "reversal": 0.0},
    )
    bh_signal = mom * 0.0 + 1.0

    mom_bt, mom_rep = unconstrained_backtest(closes, mom, cost_bps=args.cost_bps)
    ens_bt, ens_rep = unconstrained_backtest(closes, ens, cost_bps=args.cost_bps)
    _, bh_rep = unconstrained_backtest(closes, bh_signal, cost_bps=0.0)

    hold = train_test_holdout(closes, mom, train_frac=0.7, cost_bps=args.cost_bps)
    mom_folds, mom_eq = walk_forward_momentum(
        closes,
        train_bars=args.train_bars,
        test_bars=args.test_bars,
        cost_bps=args.cost_bps,
    )
    ens_folds, ens_eq = walk_forward_ensemble(
        closes,
        volume,
        train_bars=args.train_bars,
        test_bars=args.test_bars,
        cost_bps=args.cost_bps,
    )
    mom_wf = summarize_oos_equity(mom_eq)
    ens_wf = summarize_oos_equity(ens_eq)

    named = {
        "buy_and_hold": bh_rep,
        "momentum_L48_full": mom_rep,
        "ensemble_075_025_full": ens_rep,
        "momentum_holdout_IS": hold["is_report"],
        "momentum_holdout_OOS": hold["oos_report"],
        "momentum_walkforward_OOS": mom_wf,
        "ensemble_walkforward_OOS": ens_wf,
    }
    metrics = reports_to_metrics_frame(named)
    metrics.to_csv(out_dir / "metrics.csv")

    eq_path = assets / "equity_full.png"
    plot_equity_comparison(
        {
            "momentum_L48": mom_bt["equity"],
            "ensemble": ens_bt["equity"],
            "buy&hold": closes / float(closes.iloc[0]),
        },
        out_path=eq_path,
        title=f"Full-sample equity · {args.symbol}",
    )
    wf_path = assets / "walkforward_oos.png"
    plot_equity_comparison(
        {
            "momentum_WF_OOS": mom_eq,
            "ensemble_WF_OOS": ens_eq.reindex(mom_eq.index).ffill(),
        },
        out_path=wf_path,
        title="Walk-forward stitched OOS equity",
    )

    # Copy optional research plots if present
    for name in (
        "strategy_performance.png",
        "ensemble_weight_heatmap.png",
        "walkforward_fold_sharpe.png",
    ):
        src = Path("data/research_plots") / name
        if src.exists():
            shutil.copy(src, assets / name)

    images = sorted(str(p.relative_to(out_dir)) for p in assets.glob("*.png"))
    report_path = write_class_report(
        out_dir / "stat_arb_crypto_report.html",
        title="Statistical Arbitrage in Cryptocurrencies — Metrics Report",
        symbol=args.symbol,
        timeframe=args.timeframe,
        cost_bps=args.cost_bps,
        metrics=metrics,
        notes=[
            "Costs: course assumption of 7 bps fee + 13 bps slippage = 20 bps round-turn proxy per turnover.",
            "Momentum L48 is the primary candidate from in-sample tournament work.",
            "Ensemble defaults: 0.75 momentum / 0.25 quiet_burst / 0.0 reversal.",
            f"Walk-forward folds: momentum={len(mom_folds)}, ensemble={len(ens_folds)} "
            f"(train={args.train_bars}, test={args.test_bars}).",
            "Short OOS windows inflate annualized Sharpe; prefer stitched walk-forward total return and max DD.",
            "Paper-only execution; live trading is blocked by the control plane.",
        ],
        image_paths=images,
    )

    print(metrics.to_string())
    print(f"\nWrote {report_path}")
    print(f"CSV: {out_dir / 'metrics.csv'}")
    for name, rep in named.items():
        print(name, report_to_series(name, rep)[["sharpe", "max_drawdown", "total_return"]].to_dict())


if __name__ == "__main__":
    main()
