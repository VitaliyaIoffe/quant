"""IBKR paper adapter unit tests (no TWS required)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from trading.brokers import IbkrPaperBroker
from trading.config import IBConfig
from trading.domain import BrokerProfile, RunConfig, StrategyConfig
from trading.ibkr.bot import LIVE_PORTS, run_cycle
from trading.store import TradingStore


@pytest.fixture
def store(tmp_path: Path) -> TradingStore:
    return TradingStore(path=tmp_path / "test.db")


def test_ibkr_refuses_live_port(store: TradingStore):
    result = run_cycle(
        store=store,
        mode="paper",
        symbol="AAPL",
        ib_cfg=IBConfig(port=7496),
    )
    assert result["status"] == "blocked"
    assert any("live port" in r.lower() for r in result["risk"])


def test_ibkr_refuses_non_paper_mode(store: TradingStore):
    result = run_cycle(
        store=store,
        mode="live",
        symbol="AAPL",
        ib_cfg=IBConfig(port=7497),
    )
    assert result["status"] == "blocked"
    assert any("paper mode only" in r.lower() for r in result["risk"])


def test_ibkr_broker_disabled_strategy():
    adapter = IbkrPaperBroker()
    out = adapter.run(
        RunConfig(
            strategy=StrategyConfig(
                instance_id="x", strategy_id="momentum", enabled=False, parameters={}
            ),
            broker=BrokerProfile(
                profile_id="x",
                broker_id="ibkr_paper",
                mode="paper",
                symbol="AAPL",
                timeframe="1d",
                initial_cash=100_000,
                fee_bps=0.0,
                slippage_bps=0.0,
            ),
            risk_limits={},
        )
    )
    assert out["status"] == "blocked"


def test_ibkr_happy_path_with_mock_ib(store: TradingStore):
    idx = pd.date_range("2024-01-01", periods=80, freq="D")
    closes = pd.Series(range(100, 180), index=idx, dtype=float)
    ohlcv = pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": pd.Series(1_000.0, index=idx),
        }
    )

    ib = MagicMock()
    ib.isConnected.return_value = True
    ib.accountSummary.return_value = [
        MagicMock(tag="NetLiquidation", currency="USD", value="100000"),
        MagicMock(tag="TotalCashValue", currency="USD", value="50000"),
    ]

    order_status = MagicMock(status="Filled", filled=1, avgFillPrice=179.0)
    trade = MagicMock(orderStatus=order_status)

    with (
        patch("trading.ibkr.bot.get_historical_ohlcv", return_value=ohlcv),
        patch(
            "trading.ibkr.bot.get_quote",
            return_value={"last": 179.0, "close": 179.0, "bid": 178.5, "ask": 179.5},
        ),
        patch("trading.ibkr.bot.get_position_qty", return_value=0.0),
        patch("trading.ibkr.bot.summarize_positions", return_value=[]),
        patch("trading.ibkr.bot.place_market_order", return_value=trade),
        patch("trading.ibkr.bot.wait_for_fill", return_value=trade),
    ):
        result = run_cycle(
            store=store,
            strategy_id="momentum",
            strategy_parameters={"lookback": 20.0, "notional": 179.0},
            symbol="AAPL",
            timeframe="1d",
            mode="paper",
            ib_cfg=IBConfig(port=7497),
            ib=ib,
            risk_limits={"max_position": 10, "max_order_size": 5},
        )

    assert result["status"] == "ok"
    assert result["broker"] == "ibkr"
    assert result["symbol"] == "AAPL"
    assert result.get("fill") is not None or result.get("delta") is None


def test_live_ports_constant():
    assert 7496 in LIVE_PORTS and 4001 in LIVE_PORTS
