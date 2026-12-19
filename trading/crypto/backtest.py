"""Paper-style backtests driven by the strategy registry."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from trading.crypto.paper import PaperPortfolio
from trading.strategies import run_strategy


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    fills: int
    final_equity: float
    total_return_pct: float
    realized_pnl: float
    fees_paid: float


def run_strategy_backtest(
    closes: pd.Series,
    *,
    strategy_id: str = "moving_average",
    parameters: dict[str, float] | None = None,
    starting_cash: float = 10_000.0,
    fee_bps: float = 7.0,
    slippage_bps: float = 13.0,
    symbol: str = "BTC/USDT",
    warmup: int | None = None,
    volume: pd.Series | None = None,
) -> BacktestResult:
    params = dict(parameters or {})
    notional = float(params.get("notional", 1_000))
    lookback = int(
        params.get("lookback", params.get("window", params.get("vol_window", 20)))
    )
    start = warmup if warmup is not None else lookback
    if len(closes) <= start:
        raise ValueError(f"Need more than {start} bars, got {len(closes)}")

    book = PaperPortfolio(
        cash=starting_cash,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
    )
    equity = []

    for i in range(start, len(closes)):
        window = closes.iloc[: i + 1]
        vol_window = volume.iloc[: i + 1] if volume is not None else None
        price = float(closes.iloc[i])
        result = run_strategy(
            strategy_id, window, price, params, volume=vol_window
        )
        target = result.target_qty
        current = book.position(symbol)
        delta = target - current
        if abs(delta) > 1e-12:
            try:
                book.market_order(symbol, delta, price)
            except ValueError:
                pass
        equity.append((closes.index[i], book.equity({symbol: price})))

    curve = pd.Series({ts: eq for ts, eq in equity}, name="equity").sort_index()
    final = float(curve.iloc[-1])
    ret = (final / starting_cash - 1.0) * 100.0
    return BacktestResult(
        equity_curve=curve,
        fills=len(book.fills),
        final_equity=final,
        total_return_pct=ret,
        realized_pnl=book.realized_pnl,
        fees_paid=book.fees_paid,
    )


def run_ma_backtest(
    closes: pd.Series,
    *,
    starting_cash: float = 10_000.0,
    notional: float = 1_000.0,
    ma_window: int = 20,
    fee_bps: float = 7.0,
    slippage_bps: float = 13.0,
    symbol: str = "BTC/USDT",
) -> BacktestResult:
    """Backward-compatible wrapper around the generic strategy backtest."""
    return run_strategy_backtest(
        closes,
        strategy_id="moving_average",
        parameters={"window": float(ma_window), "notional": float(notional)},
        starting_cash=starting_cash,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        symbol=symbol,
    )
