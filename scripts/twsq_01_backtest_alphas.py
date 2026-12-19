#!/usr/bin/env python3
"""Compare the TWSQ alpha rules on bounded public OHLCV history."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from trading.crypto.market import fetch_ohlcv, make_exchange
from trading.crypto.paper import PaperPortfolio
from trading.twsq_alphas import (
    donchian_direction,
    sma_trend_direction,
    volatility_regime_trend_direction,
    zscore_reversion_direction,
)


def run_one(ohlcv: pd.DataFrame, strategy: str, symbol: str, notional: float, starting_cash: float, fee_bps: float, slippage_bps: float, deadband: float, annual_periods: int, parameters: dict[str, float] | None = None) -> tuple[pd.Series, pd.DataFrame, dict[str, object]]:
    """Simulate one alpha using completed bars and the next bar's opening price."""
    book = PaperPortfolio(cash=starting_cash, fee_bps=fee_bps, slippage_bps=slippage_bps)
    parameters = parameters or {}
    equity: list[tuple[object, float]] = []
    closes = ohlcv["close"].astype(float)
    for index in range(1, len(closes)):
        # Signal has access only to bars completed before this execution bar.
        history = closes.iloc[:index]
        current = 1 if book.position(symbol) > 0 else 0
        if strategy == "sma_trend":
            direction = sma_trend_direction(history, 20, 80)
        elif strategy == "zscore_reversion":
            direction = zscore_reversion_direction(history, 48, 2.0, 0.5, current)
        elif strategy == "donchian_breakout":
            signal = donchian_direction(history, 55)
            direction = signal if signal else current
        elif strategy == "volatility_regime_trend":
            direction = volatility_regime_trend_direction(
                history,
                int(parameters.get("fast_window", 20)),
                int(parameters.get("slow_window", 80)),
                int(parameters.get("volatility_window", 20)),
                float(parameters.get("minimum_volatility", 0.005)),
            )
        else:
            raise ValueError(f"Unknown strategy {strategy}")

        # The live-safe Alpha defaults are long-only: bearish signals flatten.
        execution_price = float(ohlcv["open"].iloc[index])
        target_qty = notional / execution_price if direction > 0 else 0.0
        delta = target_qty - book.position(symbol)
        if abs(delta * execution_price) >= deadband:
            try:
                book.market_order(symbol, delta, execution_price)
                book.fills[-1]["timestamp"] = str(ohlcv.index[index])
            except ValueError:
                pass  # A cost-adjusted target can marginally exceed available cash.
        equity.append((ohlcv.index[index], book.equity({symbol: float(closes.iloc[index])})))

    curve = pd.Series(dict(equity), name="equity").sort_index()
    fills = pd.DataFrame(book.fills)
    returns = curve.pct_change().dropna()
    volatility = float(returns.std(ddof=0))
    sharpe = 0.0 if volatility == 0 else float(returns.mean() / volatility * annual_periods**0.5)
    summary: dict[str, object] = {
        "strategy": strategy,
        "start": str(curve.index[0]),
        "end": str(curve.index[-1]),
        "starting_cash": starting_cash,
        "final_equity": float(curve.iloc[-1]),
        "return_pct": (float(curve.iloc[-1]) / starting_cash - 1.0) * 100.0,
        "max_drawdown_pct": float(((curve / curve.cummax()) - 1.0).min() * 100.0),
        "annualized_sharpe": sharpe,
        "filled_orders": len(fills),
        "fees_paid": float(book.fees_paid),
    }
    return curve, fills, summary


def benchmark_curve(ohlcv: pd.DataFrame, *, notional: float, starting_cash: float, fee_bps: float, slippage_bps: float) -> pd.Series:
    """Buy-and-hold the same notional sleeve, leaving the rest as cash."""
    buy_open = float(ohlcv["open"].iloc[1])
    allocation = min(notional, starting_cash)
    fill_price = buy_open * (1.0 + slippage_bps / 10_000.0)
    quantity = allocation / (fill_price * (1.0 + fee_bps / 10_000.0))
    cash = starting_cash - allocation
    closes = ohlcv["close"].iloc[1:].astype(float)
    return (cash + quantity * closes).rename("buy_and_hold_same_notional")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest all TWSQ alpha rules with realistic paper fills.")
    parser.add_argument("--symbol", default="BTC/USDT", help="CCXT symbol; use BTC/USDT for Binance")
    parser.add_argument("--freq", default="1h")
    parser.add_argument("--bars", type=int, default=1500, help="Recent candles to fetch; Binance permits up to 1500")
    parser.add_argument("--start", help="Optional inclusive UTC date, e.g. 2026-08-01")
    parser.add_argument("--end", help="Optional inclusive UTC date, e.g. 2026-09-20")
    parser.add_argument("--notional", type=float, default=1_000.0)
    parser.add_argument("--starting-cash", type=float, default=10_000.0)
    parser.add_argument("--fee-bps", type=float, default=7.0)
    parser.add_argument("--slippage-bps", type=float, default=13.0)
    parser.add_argument("--deadband", type=float, default=100.0, help="Minimum USDT adjustment before placing a rebalance order")
    parser.add_argument("--root", default="data/twsq", help="Directory for result history and charts")
    args = parser.parse_args()
    if not 80 <= args.bars <= 1500:
        raise ValueError("--bars must be between 80 and 1500")

    ohlcv = fetch_ohlcv(make_exchange("binance"), args.symbol, timeframe=args.freq, limit=args.bars)
    if args.start:
        ohlcv = ohlcv.loc[pd.Timestamp(args.start, tz="UTC") :]
    if args.end:
        end = pd.Timestamp(args.end, tz="UTC")
        if len(args.end) == 10:
            end += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        ohlcv = ohlcv.loc[:end]
    if len(ohlcv) < 80:
        raise ValueError(f"Need at least 80 selected bars; received {len(ohlcv)}")

    root = Path(args.root).resolve()
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    curves: dict[str, pd.Series] = {}
    summaries: list[dict[str, object]] = []
    annual_periods = {"1m": 365 * 24 * 60, "5m": 365 * 24 * 12, "15m": 365 * 24 * 4, "30m": 365 * 24 * 2, "1h": 365 * 24, "4h": 365 * 6, "1d": 365}.get(args.freq, 365)
    benchmark = benchmark_curve(ohlcv, notional=args.notional, starting_cash=args.starting_cash, fee_bps=args.fee_bps, slippage_bps=args.slippage_bps)
    benchmark_return = (float(benchmark.iloc[-1]) / args.starting_cash - 1.0) * 100.0
    for strategy in ("sma_trend", "zscore_reversion", "donchian_breakout"):
        curve, fills, summary = run_one(ohlcv, strategy, args.symbol, args.notional, args.starting_cash, args.fee_bps, args.slippage_bps, args.deadband, annual_periods)
        curves[strategy] = curve
        summaries.append({"run_id": run_id, "symbol": args.symbol, "freq": args.freq, "deadband": args.deadband, "benchmark_return_pct": benchmark_return, "excess_return_pct": float(summary["return_pct"]) - benchmark_return, **summary})
        curve.to_csv(run_dir / f"{strategy}_equity.csv", header=True)
        fills.to_csv(run_dir / f"{strategy}_fills.csv", index=False)

    latest = pd.DataFrame(summaries)
    summary_path = root / "strategy_summary.csv"
    all_runs = pd.concat([pd.read_csv(summary_path), latest], ignore_index=True) if summary_path.exists() else latest
    all_runs.to_csv(summary_path, index=False)
    latest.to_csv(run_dir / "summary.csv", index=False)
    figure, axis = plt.subplots(figsize=(11, 5))
    for strategy, curve in curves.items():
        axis.plot(curve.index, curve, label=strategy)
    axis.plot(benchmark.index, benchmark, label="buy_and_hold_same_notional", linestyle="--", color="black")
    axis.set(title=f"Alpha equity after costs · {args.symbol}", ylabel="USDT equity", xlabel="time")
    axis.legend()
    figure.tight_layout()
    chart_path = run_dir / "equity.png"
    figure.savefig(chart_path, dpi=160)
    print("\nBacktest comparison (long-only, after fees and slippage):")
    print(latest[["strategy", "return_pct", "excess_return_pct", "annualized_sharpe", "max_drawdown_pct", "filled_orders", "fees_paid", "final_equity"]].to_string(index=False))
    print(f"\nOpen this chart: {chart_path}")
    print(f"Latest run details: {run_dir}")
    print(f"All runs, one row per strategy: {summary_path}")


if __name__ == "__main__":
    main()
