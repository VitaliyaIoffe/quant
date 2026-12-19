"""Shared, venue-agnostic contracts for the trading service."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class StrategyConfig:
    instance_id: str
    strategy_id: str
    enabled: bool
    parameters: dict[str, float]


@dataclass(frozen=True)
class BrokerProfile:
    profile_id: str
    broker_id: str
    mode: str
    symbol: str
    timeframe: str
    initial_cash: float
    fee_bps: float
    slippage_bps: float


@dataclass(frozen=True)
class RunConfig:
    strategy: StrategyConfig
    broker: BrokerProfile
    risk_limits: dict[str, float]


@dataclass(frozen=True)
class OrderIntent:
    strategy_instance_id: str
    broker_profile_id: str
    symbol: str
    current_qty: float
    target_qty: float
    mark_price: float


@dataclass(frozen=True)
class RiskDecision:
    approved: bool
    quantity: float | None
    reasons: list[str]


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    symbol: str
    quantity: float
    fill_price: float | None
    fee: float | None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PortfolioSnapshot:
    broker_profile_id: str
    strategy_instance_id: str
    symbol: str
    equity: float
    cash: float
    position_qty: float
    mark_price: float


class Strategy(Protocol):
    def __call__(
        self, closes: Any, price: float, parameters: dict[str, float]
    ) -> Any: ...


class Broker(Protocol):
    def run(self, config: RunConfig) -> dict[str, Any]: ...
