#!/usr/bin/env python3
"""
Re-test H4 JIT liquidity fade on shorter timeframes + dollar-volume proxy.

Writes:
  data/research_jit_short_tf.csv
  data/research_plots/jit_short_tf_sharpe.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from trading.crypto.market import make_exchange
from trading.research import (
    fetch_ohlcv_paginated,
    jit_liquidity_signal,
    jit_parameter_grid,
    report_to_series,
    unconstrained_backtest,
)


def _periods_per_year(timeframe: str) -> float:
    mapping = {
        "5m": 12 * 24 * 365,
        "15m": 4 * 24 * 365,
        "1h": 24 * 365,
        "4h": 6 * 365,
        "1d": 365,
    }
    return float(mapping.get(timeframe, 24 * 365))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC/USDT")
    parser.add_argument("--bars", type=int, default=3000)
    parser.add_argument("--cost-bps", type=float, default=20.0)
    parser.add_argument(
        "--timeframes",
        nargs="+",
        default=["5m", "15m", "1h"],
    )
    args = parser.parse_args()

    exchange = make_exchange("binance")
    Path("data").mkdir(exist_ok=True)
    plots = Path("data/research_plots")
    plots.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for tf in args.timeframes:
        print(f"=== {args.symbol} {tf} ===")
        ohlcv = fetch_ohlcv_paginated(
            exchange, args.symbol, tf, max_bars=args.bars
        )
        closes, volume = ohlcv["close"], ohlcv["volume"]
        ppy = _periods_per_year(tf)

        for label, kwargs in (
            ("jit_volume", {"use_dollar_volume": False}),
            ("jit_dollar_volume", {"use_dollar_volume": True}),
        ):
            signal = jit_liquidity_signal(closes, volume, **kwargs)
            _, rep = unconstrained_backtest(
                closes, signal, cost_bps=args.cost_bps, periods_per_year=ppy
            )
            row = report_to_series(f"{tf}_{label}", rep).to_dict()
            row.update({"timeframe": tf, "variant": label, "symbol": args.symbol})
            rows.append(row)
            print(f"  {label}: sharpe={rep.sharpe:.3f} ret={rep.total_return:.3%} dd={rep.max_drawdown:.3%}")

        # Compact grid on 15m / 5m only
        if tf in {"5m", "15m"}:
            grid = jit_parameter_grid(
                closes,
                volume,
                vol_mults=[2.0, 3.0, 4.0],
                hold_bars_list=[1, 2, 4],
                move_quantiles=[0.9],
                cost_bps=args.cost_bps,
                periods_per_year=ppy,
            )
            best = grid.iloc[0]
            print(
                f"  best grid: vol_mult={best['vol_mult']} hold={best['hold_bars']} "
                f"sharpe={best['sharpe']:.3f}"
            )
            grid_path = Path(f"data/research_jit_grid_{tf}.csv")
            grid.to_csv(grid_path)

    table = pd.DataFrame(rows)
    table.to_csv("data/research_jit_short_tf.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    pivot = table.pivot(index="timeframe", columns="variant", values="sharpe")
    pivot.plot(kind="bar", ax=ax)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"JIT fade Sharpe by TF · {args.symbol} · {args.cost_bps:.0f}bps")
    ax.set_ylabel("Sharpe")
    fig.tight_layout()
    out = plots / "jit_short_tf_sharpe.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print("\n=== Summary ===")
    print(table[["timeframe", "variant", "sharpe", "total_return", "max_drawdown", "n_trades"]].to_string(index=False))
    print(f"\nWrote data/research_jit_short_tf.csv and {out}")


if __name__ == "__main__":
    main()
