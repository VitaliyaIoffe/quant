#!/usr/bin/env python3
"""
Strategy performance comparison + weighted ensemble search.

Writes:
  data/research_strategy_performance.csv
  data/research_ensemble_weights.csv
  data/research_plots/strategy_performance.png
  data/research_plots/ensemble_equity.png
  data/research_plots/ensemble_weight_heatmap.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from trading.crypto.market import make_exchange
from trading.research import (
    build_component_signals,
    combine_signals,
    ensemble_weight_search,
    fetch_ohlcv_paginated,
    report_to_series,
    sharpe_weighted_ensemble,
    strategy_performance_table,
    unconstrained_backtest,
)
from trading.research.plots import (
    plot_ensemble_weight_heatmap,
    plot_equity_comparison,
    plot_performance_table_bars,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--bars", type=int, default=1500)
    parser.add_argument("--cost-bps", type=float, default=20.0)
    parser.add_argument("--plots-dir", default="data/research_plots")
    args = parser.parse_args()

    exchange = make_exchange("binance")
    ohlcv = fetch_ohlcv_paginated(
        exchange, args.symbol, args.timeframe, max_bars=args.bars
    )
    closes, volume = ohlcv["close"], ohlcv["volume"]
    components = build_component_signals(closes, volume)

    print("=== Component performance ===")
    table, frames = strategy_performance_table(
        closes, components, cost_bps=args.cost_bps
    )
    print(table.to_string())
    Path("data").mkdir(exist_ok=True)
    table.to_csv("data/research_strategy_performance.csv")

    print("\n=== Ensemble weight search (mom / burst / rev) ===")
    search = ensemble_weight_search(
        closes,
        components,
        include=("momentum", "quiet_burst", "reversal"),
        cost_bps=args.cost_bps,
    )
    print(search.head(10).to_string(index=False))
    search.to_csv("data/research_ensemble_weights.csv", index=False)

    best = search.iloc[0]
    best_weights = {
        "momentum": float(best["w_momentum"]),
        "quiet_burst": float(best["w_quiet_burst"]),
        "reversal": float(best["w_reversal"]),
    }
    print("\nBest grid weights:", best_weights)

    best_signal = combine_signals(
        {
            "momentum": components["momentum"],
            "quiet_burst": components["quiet_burst"],
            "reversal": components["reversal"],
        },
        weights=best_weights,
    )
    best_bt, best_rep = unconstrained_backtest(
        closes, best_signal, cost_bps=args.cost_bps
    )
    print(report_to_series("ensemble_best_grid", best_rep))

    print("\n=== Sharpe-weighted ensemble ===")
    sharpe_signal, sharpe_w, _ = sharpe_weighted_ensemble(
        closes,
        {
            "momentum": components["momentum"],
            "quiet_burst": components["quiet_burst"],
            "reversal": components["reversal"],
        },
        cost_bps=args.cost_bps,
    )
    print("Sharpe weights:", {k: round(v, 4) for k, v in sharpe_w.items()})
    sharpe_bt, sharpe_rep = unconstrained_backtest(
        closes, sharpe_signal, cost_bps=args.cost_bps
    )
    print(report_to_series("ensemble_sharpe_w", sharpe_rep))

    equal = combine_signals(
        {
            "momentum": components["momentum"],
            "quiet_burst": components["quiet_burst"],
            "reversal": components["reversal"],
        }
    )
    equal_bt, equal_rep = unconstrained_backtest(closes, equal, cost_bps=args.cost_bps)
    print(report_to_series("ensemble_equal", equal_rep))

    plots = Path(args.plots_dir)
    plots.mkdir(parents=True, exist_ok=True)
    plot_performance_table_bars(
        table,
        out_path=plots / "strategy_performance.png",
        title=f"Strategy Sharpe · {args.symbol}",
    )
    plot_ensemble_weight_heatmap(
        search,
        out_path=plots / "ensemble_weight_heatmap.png",
        title="Ensemble Sharpe · w_momentum × w_quiet_burst",
    )
    equity = {
        "momentum": frames["momentum"]["equity"],
        "quiet_burst": frames["quiet_burst"]["equity"],
        "reversal": frames["reversal"]["equity"],
        "ensemble_best_grid": best_bt["equity"],
        "ensemble_sharpe_w": sharpe_bt["equity"],
        "ensemble_equal": equal_bt["equity"],
        "buy&hold": closes / float(closes.iloc[0]),
    }
    plot_equity_comparison(
        equity,
        out_path=plots / "ensemble_equity.png",
        title=f"Strategies + ensembles · {args.symbol}",
    )
    print(f"\nPlots saved under {plots}")


if __name__ == "__main__":
    main()
