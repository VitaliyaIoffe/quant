"""Risk checks between strategy intent and broker execution."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RiskManager:
    max_position: float = 10.0
    max_order_size: float = 5.0
    kill_switch: bool = False
    reasons: list[str] = field(default_factory=list)
    qty_tolerance: float = 1e-12

    def arm_kill_switch(self, reason: str = "manual") -> None:
        self.kill_switch = True
        self.reasons.append(f"KILL SWITCH: {reason}")

    def approve(
        self,
        *,
        symbol: str,
        current_qty: float,
        target_qty: float,
    ) -> float | None:
        """
        Return order quantity with sign convention:
          >0 BUY, <0 SELL, None = no trade / rejected.
        """
        self.reasons.clear()

        if self.kill_switch:
            self.reasons.append("rejected: kill switch is ON")
            return None

        target = float(target_qty)
        if abs(target) > self.max_position:
            self.reasons.append(
                f"clamped target {target} to max_position={self.max_position}"
            )
            target = self.max_position if target > 0 else -self.max_position

        delta = target - float(current_qty)
        if abs(delta) <= self.qty_tolerance:
            self.reasons.append("no trade: already at target")
            return None

        if abs(delta) > self.max_order_size:
            self.reasons.append(
                f"clamped order {delta} to max_order_size={self.max_order_size}"
            )
            delta = self.max_order_size if delta > 0 else -self.max_order_size

        projected = float(current_qty) + delta
        if abs(projected) > self.max_position + self.qty_tolerance:
            self.reasons.append(
                f"rejected: projected position {projected} exceeds max_position"
            )
            return None

        self.reasons.append(
            f"approved {symbol}: current={current_qty} target={target} delta={delta}"
        )
        return delta
