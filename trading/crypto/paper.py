"""Local paper exchange: real prices in, virtual fills / P&L out."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Fill:
    timestamp: str
    symbol: str
    side: str
    qty: float
    price: float
    fee: float
    notional: float


@dataclass
class PaperPortfolio:
    cash: float
    positions: dict[str, float] = field(default_factory=dict)
    avg_cost: dict[str, float] = field(default_factory=dict)
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    fills: list[dict[str, Any]] = field(default_factory=list)
    fee_bps: float = 10.0
    slippage_bps: float = 5.0

    def position(self, symbol: str) -> float:
        return float(self.positions.get(symbol, 0.0))

    def equity(self, marks: dict[str, float]) -> float:
        eq = self.cash
        for sym, qty in self.positions.items():
            if qty == 0:
                continue
            if sym not in marks:
                raise KeyError(f"Missing mark price for {sym}")
            eq += qty * marks[sym]
        return eq

    def _apply_slippage(self, side: str, mid: float) -> float:
        slip = self.slippage_bps / 10_000.0
        if side == "BUY":
            return mid * (1.0 + slip)
        return mid * (1.0 - slip)

    def market_order(self, symbol: str, qty: float, mid_price: float) -> Fill:
        """qty > 0 BUY, qty < 0 SELL. Fills immediately at slipped mid + fee."""
        if qty == 0:
            raise ValueError("qty must be non-zero")
        if mid_price <= 0:
            raise ValueError("mid_price must be positive")

        side = "BUY" if qty > 0 else "SELL"
        abs_qty = abs(float(qty))
        px = self._apply_slippage(side, float(mid_price))
        notional = abs_qty * px
        fee = notional * (self.fee_bps / 10_000.0)

        if side == "BUY":
            cost = notional + fee
            if cost > self.cash + 1e-9:
                raise ValueError(
                    f"Insufficient cash: need {cost:.4f}, have {self.cash:.4f}"
                )
            prev_qty = self.position(symbol)
            prev_cost = self.avg_cost.get(symbol, 0.0) * prev_qty
            new_qty = prev_qty + abs_qty
            self.avg_cost[symbol] = (prev_cost + notional) / new_qty if new_qty else 0.0
            self.positions[symbol] = new_qty
            self.cash -= cost
        else:
            held = self.position(symbol)
            if abs_qty > held + 1e-12:
                raise ValueError(f"Insufficient position: have {held}, sell {abs_qty}")
            avg = self.avg_cost.get(symbol, px)
            proceeds = notional - fee
            self.realized_pnl += (px - avg) * abs_qty - fee
            new_qty = held - abs_qty
            self.positions[symbol] = new_qty
            if new_qty <= 1e-12:
                self.positions[symbol] = 0.0
                self.avg_cost.pop(symbol, None)
            self.cash += proceeds

        self.fees_paid += fee
        fill = Fill(
            timestamp=_utc_now(),
            symbol=symbol,
            side=side,
            qty=abs_qty,
            price=px,
            fee=fee,
            notional=notional,
        )
        self.fills.append(asdict(fill))
        return fill

    def summary(self, marks: dict[str, float]) -> dict[str, Any]:
        return {
            "cash": self.cash,
            "positions": dict(self.positions),
            "avg_cost": dict(self.avg_cost),
            "realized_pnl": self.realized_pnl,
            "fees_paid": self.fees_paid,
            "equity": self.equity(marks),
            "n_fills": len(self.fills),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "cash": self.cash,
            "positions": self.positions,
            "avg_cost": self.avg_cost,
            "realized_pnl": self.realized_pnl,
            "fees_paid": self.fees_paid,
            "fills": self.fills,
            "fee_bps": self.fee_bps,
            "slippage_bps": self.slippage_bps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PaperPortfolio:
        return cls(
            cash=float(data["cash"]),
            positions={k: float(v) for k, v in data.get("positions", {}).items()},
            avg_cost={k: float(v) for k, v in data.get("avg_cost", {}).items()},
            realized_pnl=float(data.get("realized_pnl", 0.0)),
            fees_paid=float(data.get("fees_paid", 0.0)),
            fills=list(data.get("fills", [])),
            fee_bps=float(data.get("fee_bps", 10.0)),
            slippage_bps=float(data.get("slippage_bps", 5.0)),
        )


def load_portfolio(path: str | Path, *, starting_cash: float, fee_bps: float, slippage_bps: float) -> PaperPortfolio:
    p = Path(path)
    if not p.exists():
        return PaperPortfolio(
            cash=starting_cash,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
        )
    data = json.loads(p.read_text())
    portfolio = PaperPortfolio.from_dict(data)
    # keep fee model from config if file is older
    portfolio.fee_bps = fee_bps
    portfolio.slippage_bps = slippage_bps
    return portfolio


def save_portfolio(path: str | Path, portfolio: PaperPortfolio) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(portfolio.to_dict(), indent=2))


def migrate_portfolio_state(source: str | Path, target: str | Path) -> bool:
    """Copy a valid legacy JSON paper book once; returns whether migration occurred."""
    source_path, target_path = Path(source), Path(target)
    if target_path.exists() or not source_path.exists():
        return False
    # Validate the legacy state before copying it into the new profile location.
    PaperPortfolio.from_dict(json.loads(source_path.read_text()))
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(source_path.read_text())
    return True
