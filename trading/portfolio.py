"""Portfolio / position state from IBKR."""

from __future__ import annotations

from ib_async import IB


def get_position_qty(ib: IB, symbol: str) -> float:
    """Current net position for symbol across all accounts managed by this session."""
    symbol = symbol.upper()
    total = 0.0
    for pos in ib.positions():
        if pos.contract.symbol.upper() == symbol:
            total += float(pos.position)
    return total


def summarize_positions(ib: IB) -> list[dict]:
    rows = []
    for pos in ib.positions():
        rows.append(
            {
                "account": pos.account,
                "symbol": pos.contract.symbol,
                "qty": float(pos.position),
                "avgCost": float(pos.avgCost),
            }
        )
    return rows
