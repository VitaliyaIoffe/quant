#!/usr/bin/env python3
"""Pre-specify/select a volatility-regime trend rule, then validate it out of sample."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

# Both runners live in this directory; direct execution puts it on sys.path.
from twsq_01_backtest_alphas import benchmark_curve, run_one
from trading.crypto.market import fetch_ohlcv, make_exchange


FREQ = "4h"
BARS = 1500
NOTIONAL = 1_000.0
STARTING_CASH = 10_000.0
FEE_BPS = 7.0
SLIPPAGE_BPS = 13.0
DEADBAND = 100.0
ANNUAL_PERIODS = 365 * 6
# This small threshold grid is fixed before reading this run's performance.
THRESHOLDS = (0.0, 0.0025, 0.0050, 0.0075, 0.0100)


def _evaluate(ohlcv: pd.DataFrame, threshold: float, symbol: str) -> tuple[pd.Series, dict[str, object]]:
    curve, _, metrics = run_one(
        ohlcv,
        "volatility_regime_trend",
        symbol,
        NOTIONAL,
        STARTING_CASH,
        FEE_BPS,
        SLIPPAGE_BPS,
        DEADBAND,
        ANNUAL_PERIODS,
        {"minimum_volatility": threshold},
    )
    benchmark = benchmark_curve(
        ohlcv,
        notional=NOTIONAL,
        starting_cash=STARTING_CASH,
        fee_bps=FEE_BPS,
        slippage_bps=SLIPPAGE_BPS,
    )
    benchmark_return = (float(benchmark.iloc[-1]) / STARTING_CASH - 1.0) * 100.0
    metrics.update(
        minimum_volatility=threshold,
        benchmark_return_pct=benchmark_return,
        excess_return_pct=float(metrics["return_pct"]) - benchmark_return,
    )
    return curve, metrics


def main() -> None:
    exchange = make_exchange("binance")
    btc = fetch_ohlcv(exchange, "BTC/USDT", timeframe=FREQ, limit=BARS).astype(float)
    eth = fetch_ohlcv(exchange, "ETH/USDT", timeframe=FREQ, limit=BARS).astype(float)
    split = int(len(btc) * 0.60)
    train_btc, validation_btc = btc.iloc[:split], btc.iloc[split:]

    selection_rows: list[dict[str, object]] = []
    for threshold in THRESHOLDS:
        _, metrics = _evaluate(train_btc, threshold, "BTC/USDT")
        selection_rows.append(metrics)
    selection = pd.DataFrame(selection_rows).sort_values(
        ["excess_return_pct", "annualized_sharpe"], ascending=False
    )
    chosen = float(selection.iloc[0]["minimum_volatility"])

    btc_curve, btc_metrics = _evaluate(validation_btc, chosen, "BTC/USDT")
    eth_curve, eth_metrics = _evaluate(eth, chosen, "ETH/USDT")
    validation = pd.DataFrame([
        {"sample": "BTC_later_40pct", **btc_metrics},
        {"sample": "ETH_cross_asset", **eth_metrics},
    ])
    passed = bool(
        (validation["excess_return_pct"] > 0).all()
        and (validation["annualized_sharpe"] > 1.0).all()
        and (validation["max_drawdown_pct"] >= -10.0).all()
    )

    root = Path("data/twsq/volatility_regime").resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    selection.to_csv(root / f"{run_id}_selection.csv", index=False)
    validation.to_csv(root / f"{run_id}_validation.csv", index=False)
    btc_curve.to_csv(root / f"{run_id}_btc_validation_equity.csv", header=True)
    eth_curve.to_csv(root / f"{run_id}_eth_validation_equity.csv", header=True)

    print("=== BTC training selection (threshold was selected here only) ===")
    print(selection[["minimum_volatility", "excess_return_pct", "annualized_sharpe", "max_drawdown_pct", "filled_orders"]].to_string(index=False))
    print(f"\nChosen per-bar volatility floor: {chosen:.4f}")
    print("\n=== Unseen validation ===")
    print(validation[["sample", "return_pct", "excess_return_pct", "annualized_sharpe", "max_drawdown_pct", "filled_orders"]].to_string(index=False))
    print("\nPAPER-TRADING CANDIDATE" if passed else "\nREJECT: does not pass all validation gates")
    print(f"Artifacts: {root}")


if __name__ == "__main__":
    main()
