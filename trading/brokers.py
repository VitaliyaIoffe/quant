"""Broker registry used by the UI and scheduler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from trading.crypto.bot import run_cycle
from trading.crypto.config import CryptoConfig
from trading.crypto.paper import migrate_portfolio_state
from trading.domain import RunConfig


@dataclass(frozen=True)
class BrokerProfile:
    broker_id: str
    label: str
    supports_paper: bool
    requires_local_terminal: bool
    description: str


BROKERS: dict[str, BrokerProfile] = {
    "crypto_paper": BrokerProfile(
        broker_id="crypto_paper",
        label="Crypto Paper (CCXT market data)",
        supports_paper=True,
        requires_local_terminal=False,
        description="Real public prices, virtual portfolio and fills.",
    ),
    "ibkr_paper": BrokerProfile(
        broker_id="ibkr_paper",
        label="IBKR Paper (TWS)",
        supports_paper=True,
        requires_local_terminal=True,
        description="Requires TWS/IB Gateway paper session on this machine.",
    ),
}


def available_brokers() -> dict[str, BrokerProfile]:
    return BROKERS.copy()


class CryptoPaperBroker:
    """CCXT public data plus the local simulated execution engine."""

    broker_id = "crypto_paper"

    def health(self) -> dict[str, str]:
        return {"status": "ready", "detail": "Public CCXT data and local paper fills."}

    def run(self, config: RunConfig, **kwargs: Any) -> dict[str, Any]:
        if not config.strategy.enabled:
            return {
                "status": "blocked",
                "broker": self.broker_id,
                "strategy_instance_id": config.strategy.instance_id,
                "risk": ["rejected: strategy profile is disabled"],
            }
        settings = kwargs.pop("settings", CryptoConfig.from_env())
        if not isinstance(settings, CryptoConfig):
            raise TypeError("settings must be CryptoConfig")
        settings = CryptoConfig(
            **{
                **settings.__dict__,
                "symbol": config.broker.symbol,
                "timeframe": config.broker.timeframe,
                "paper_cash": config.broker.initial_cash,
                "fee_bps": config.broker.fee_bps,
                "slippage_bps": config.broker.slippage_bps,
                "mode": "paper",
                "state_path": f"data/paper_{config.broker.profile_id}.json",
            }
        )
        migrate_portfolio_state("data/paper_portfolio.json", settings.state_path)
        return run_cycle(
            settings,
            strategy_id=config.strategy.strategy_id,
            strategy_parameters=config.strategy.parameters,
            strategy_instance_id=config.strategy.instance_id,
            broker_profile_id=config.broker.profile_id,
            risk_limits=config.risk_limits,
            **kwargs,
        )


class IbkrPaperBroker:
    """IBKR paper adapter: TWS/Gateway paper ports only, same control plane as crypto."""

    broker_id = "ibkr_paper"

    def health(self) -> dict[str, str]:
        from trading.ibkr import probe_connection

        return probe_connection()

    def run(self, config: RunConfig, **kwargs: Any) -> dict[str, Any]:
        if not config.strategy.enabled:
            return {
                "status": "blocked",
                "broker": self.broker_id,
                "strategy_instance_id": config.strategy.instance_id,
                "risk": ["rejected: strategy profile is disabled"],
            }
        if config.broker.mode != "paper":
            return {
                "status": "blocked",
                "broker": self.broker_id,
                "strategy_instance_id": config.strategy.instance_id,
                "risk": ["rejected: IBKR adapter accepts paper mode only"],
            }
        from trading.ibkr import run_cycle as ibkr_run_cycle

        kwargs.pop("settings", None)  # CryptoConfig is not used for IBKR
        return ibkr_run_cycle(
            strategy_id=config.strategy.strategy_id,
            strategy_parameters=config.strategy.parameters,
            strategy_instance_id=config.strategy.instance_id,
            broker_profile_id=config.broker.profile_id,
            risk_limits=config.risk_limits,
            symbol=config.broker.symbol,
            timeframe=config.broker.timeframe,
            mode="paper",
            **kwargs,
        )


ADAPTERS = {
    "crypto_paper": CryptoPaperBroker(),
    "ibkr_paper": IbkrPaperBroker(),
}


def run_broker_cycle(
    broker_id: str, config: RunConfig, **kwargs: Any
) -> dict:
    """Dispatch through a stable broker contract."""
    try:
        adapter = ADAPTERS[broker_id]
    except KeyError as exc:
        raise ValueError(f"Unknown broker: {broker_id}") from exc
    return adapter.run(config, **kwargs)
