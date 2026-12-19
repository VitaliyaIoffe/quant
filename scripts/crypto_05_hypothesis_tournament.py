#!/usr/bin/env python3
"""
Run the class-project hypothesis tournament across assets + parameter grids.

Saves CSV tables and PNG plots under data/.

Examples:
  python scripts/crypto_05_hypothesis_tournament.py
  python scripts/crypto_05_hypothesis_tournament.py --symbols BTC/USDT,ETH/USDT,SOL/USDT
"""

from __future__ import annotations

import argparse
from pathlib import Path

from trading.crypto.market import make_exchange
from trading.research import (
    combine_signals,
    fetch_ohlcv_paginated,
    jit_parameter_grid,
    jit_liquidity_signal,
    momentum_signal,
    multi_asset_tournament,
    quiet_burst_momentum_signal,
    quiet_burst_parameter_grid,
    report_to_series,
    unconstrained_backtest,
)
from trading.research.plots import save_tournament_plots


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--symbols",
        default="BTC/USDT,ETH/USDT,SOL/USDT",
        help="Comma-separated CCXT symbols",
    )
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--bars", type=int, default=1500)
    parser.add_argument("--cost-bps", type=float, default=20.0)
    parser.add_argument(
        "--out",
        default="data/research_tournament.csv",
        help="Where to write the multi-asset table",
    )
    parser.add_argument(
        "--plots-dir",
        default="data/research_plots",
        help="Directory for PNG research figures",
    )
    args = parser.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    exchange = make_exchange("binance")

    print("=== Multi-asset hypothesis tournament ===")
    multi = multi_asset_tournament(
        exchange,
        symbols,
        timeframe=args.timeframe,
        max_bars=args.bars,
        cost_bps=args.cost_bps,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    multi.to_csv(out, index=False)
    print(multi.groupby("symbol").head(3).to_string(index=False))
    print(f"\nSaved: {out}")

    # Focus grids on BTC
    btc = fetch_ohlcv_paginated(exchange, "BTC/USDT", args.timeframe, max_bars=args.bars)
    print("\n=== H4 JIT parameter grid (top 8) ===")
    jit_grid = jit_parameter_grid(btc["close"], btc["volume"], cost_bps=args.cost_bps)
    print(
        jit_grid.head(8)[
            [
                "vol_mult",
                "hold_bars",
                "move_quantile",
                "sharpe",
                "max_drawdown",
                "active_frac",
                "n_trades",
            ]
        ].to_string(index=False)
    )
    jit_grid.to_csv("data/research_jit_grid.csv", index=False)

    print("\n=== H7 quiet→burst parameter grid (top 8) ===")
    burst_grid = quiet_burst_parameter_grid(
        btc["close"], btc["volume"], cost_bps=args.cost_bps
    )
    print(
        burst_grid.head(8)[
            [
                "burst_mult",
                "hold_bars",
                "mom_lookback",
                "sharpe",
                "max_drawdown",
                "active_frac",
                "n_trades",
            ]
        ].to_string(index=False)
    )
    burst_grid.to_csv("data/research_burst_grid.csv", index=False)

    mom_sig = momentum_signal(btc["close"], 48)
    burst_sig = quiet_burst_momentum_signal(
        btc["close"], btc["volume"], burst_mult=3.0, hold_bars=4
    )
    blend = combine_signals({"mom": mom_sig, "burst": burst_sig})

    print("\n=== Blend H1 momentum + H7 quiet burst (equal weight) ===")
    mom_bt, _ = unconstrained_backtest(btc["close"], mom_sig, cost_bps=args.cost_bps)
    burst_bt, burst_rep = unconstrained_backtest(
        btc["close"], burst_sig, cost_bps=args.cost_bps
    )
    blend_bt, blend_rep = unconstrained_backtest(
        btc["close"], blend, cost_bps=args.cost_bps
    )
    print(report_to_series("H1+H7", blend_rep))
    print(report_to_series("H7_tuned", burst_rep))

    best = jit_grid.iloc[0]
    best_sig = jit_liquidity_signal(
        btc["close"],
        btc["volume"],
        vol_mult=float(best["vol_mult"]),
        hold_bars=int(best["hold_bars"]),
        move_quantile=float(best["move_quantile"]),
    )
    jit_bt, best_jit = unconstrained_backtest(
        btc["close"], best_sig, cost_bps=args.cost_bps
    )
    print("\nBest JIT from grid:")
    print(report_to_series("best_jit", best_jit))

    buy_hold = btc["close"] / float(btc["close"].iloc[0])
    equity_curves = {
        "H1 momentum L48": mom_bt["equity"],
        "H7 quiet→burst": burst_bt["equity"],
        "H1+H7 blend": blend_bt["equity"],
        "H4 best JIT": jit_bt["equity"],
        "buy&hold": buy_hold,
    }

    print("\n=== Saving plots ===")
    saved = save_tournament_plots(
        multi=multi,
        jit_grid=jit_grid,
        burst_grid=burst_grid,
        equity_curves=equity_curves,
        plots_dir=args.plots_dir,
        focus_symbol="BTC/USDT",
    )
    for path in saved:
        print("plot:", path)


if __name__ == "__main__":
    main()
