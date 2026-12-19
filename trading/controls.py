"""Persisted server-side trading controls."""

from __future__ import annotations

from dataclasses import dataclass

from trading.alerts import emit_alert
from trading.domain import OrderIntent
from trading.store import TradingStore


@dataclass(frozen=True)
class ControlDecision:
    approved: bool
    reasons: list[str]


class ControlPlane:
    """Control checks that must run before risk checks and execution."""

    def __init__(self, store: TradingStore) -> None:
        self.store = store

    def preflight(
        self,
        *,
        requested_mode: str,
        scope: str = "global",
        broker_scope: str | None = None,
    ) -> ControlDecision:
        control_sets = [self.store.get_controls("global")]
        if scope != "global":
            control_sets.append(self.store.get_controls(scope))
        if broker_scope and broker_scope not in {"global", scope}:
            control_sets.append(self.store.get_controls(broker_scope))

        reasons: list[str] = []
        for state in control_sets:
            if state["kill_switch"]:
                reasons.append(f"rejected: kill switch armed for {state['scope']}")
            if state["paper_only"] and requested_mode != "paper":
                reasons.append("rejected: server is configured PAPER ONLY")
            if state["mode"] == "observe":
                reasons.append(f"rejected: {state['scope']} is in observe mode")
            if state["mode"] == "paper" and requested_mode != "paper":
                reasons.append(f"rejected: {state['scope']} permits paper only")

        return ControlDecision(approved=not reasons, reasons=reasons)

    def approve_intent(
        self, intent: OrderIntent, scope: str, current_equity: float
    ) -> ControlDecision:
        """Apply durable notional/order-rate limits before broker execution."""
        limits = {
            **self.store.get_risk_limits("global"),
            **self.store.get_risk_limits(scope),
        }
        delta = intent.target_qty - intent.current_qty
        order_notional = abs(delta * intent.mark_price)
        projected_notional = abs(intent.target_qty * intent.mark_price)
        reasons: list[str] = []
        if limit := limits.get("max_order_notional"):
            if order_notional > limit:
                reasons.append(
                    f"rejected: order notional {order_notional:.2f} exceeds {limit:.2f}"
                )
        if limit := limits.get("max_position_notional"):
            if projected_notional > limit:
                reasons.append(
                    f"rejected: projected notional {projected_notional:.2f} exceeds {limit:.2f}"
                )
        if limit := limits.get("max_orders_per_day"):
            if self.store.orders_today(scope) >= int(limit):
                reasons.append(f"rejected: daily order limit {int(limit)} reached")
        stats = self.store.portfolio_risk_stats(intent.strategy_instance_id)
        if limit := limits.get("max_daily_loss"):
            if (
                stats["day_start_equity"] > 0
                and stats["day_start_equity"] - current_equity >= limit
            ):
                reasons.append(f"rejected: daily loss limit {limit:.2f} reached")
                emit_alert(
                    event="daily_loss_limit",
                    severity="critical",
                    scope=scope,
                    message=(
                        f"Daily loss limit hit for {intent.strategy_instance_id}: "
                        f"equity={current_equity:.2f} limit={limit:.2f}"
                    ),
                    payload={
                        "strategy_instance_id": intent.strategy_instance_id,
                        "current_equity": current_equity,
                        "day_start_equity": stats["day_start_equity"],
                        "limit": limit,
                    },
                )
        if limit := limits.get("max_drawdown"):
            if stats["peak_equity"] > 0 and (
                (stats["peak_equity"] - current_equity) / stats["peak_equity"]
            ) >= limit:
                reasons.append(f"rejected: drawdown limit {limit:.2%} reached")
                emit_alert(
                    event="drawdown_limit",
                    severity="critical",
                    scope=scope,
                    message=(
                        f"Drawdown limit hit for {intent.strategy_instance_id}: "
                        f"equity={current_equity:.2f} peak={stats['peak_equity']:.2f}"
                    ),
                    payload={
                        "strategy_instance_id": intent.strategy_instance_id,
                        "current_equity": current_equity,
                        "peak_equity": stats["peak_equity"],
                        "limit": limit,
                    },
                )
        return ControlDecision(approved=not reasons, reasons=reasons)

    def arm_kill_switch(self, reason: str, scope: str = "global") -> None:
        self.store.update_controls(scope=scope, kill_switch=True, reason=reason)
        self.store.audit("kill_switch_armed", scope, {"reason": reason})
        emit_alert(
            event="kill_switch_armed",
            severity="critical",
            scope=scope,
            message=f"Kill switch armed ({scope}): {reason}",
            payload={"reason": reason},
        )

    def disarm_kill_switch(self, reason: str, scope: str = "global") -> None:
        self.store.update_controls(scope=scope, kill_switch=False, reason=reason)
        self.store.audit("kill_switch_disarmed", scope, {"reason": reason})
        emit_alert(
            event="kill_switch_disarmed",
            severity="info",
            scope=scope,
            message=f"Kill switch disarmed ({scope}): {reason}",
            payload={"reason": reason},
        )
