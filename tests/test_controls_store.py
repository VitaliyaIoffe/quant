"""Tests for persisted execution controls."""

from __future__ import annotations

from trading.controls import ControlPlane
from trading.domain import OrderIntent
from trading.store import TradingStore


def test_kill_switch_is_persisted_and_blocks_paper_cycle(tmp_path):
    path = tmp_path / "trading.db"
    store = TradingStore(path)
    controls = ControlPlane(store)

    assert controls.preflight(requested_mode="paper").approved
    controls.arm_kill_switch("test emergency")

    # A fresh store instance proves this is not process-local UI state.
    after_restart = ControlPlane(TradingStore(path))
    decision = after_restart.preflight(requested_mode="paper")
    assert not decision.approved
    assert "kill switch" in decision.reasons[0]


def test_observe_mode_blocks_orders(tmp_path):
    store = TradingStore(tmp_path / "trading.db")
    store.update_controls(mode="observe", reason="maintenance")
    decision = ControlPlane(store).preflight(requested_mode="paper")
    assert not decision.approved
    assert "observe mode" in decision.reasons[0]


def test_paper_only_rejects_live(tmp_path):
    store = TradingStore(tmp_path / "trading.db")
    decision = ControlPlane(store).preflight(requested_mode="live")
    assert not decision.approved
    assert any("PAPER ONLY" in reason for reason in decision.reasons)


def test_snapshot_and_audit_history(tmp_path):
    store = TradingStore(tmp_path / "trading.db")
    store.audit("risk_decision", "global", {"approved": True})
    store.snapshot(
        broker="crypto_paper",
        strategy_id="moving_average",
        symbol="BTC/USDT",
        equity=10_001,
        cash=9_000,
        position_qty=0.01,
        mark_price=100_000,
        payload={"signal": "BUY"},
    )
    assert store.recent_audit()[0]["event_type"] == "risk_decision"
    assert store.equity_history()[0]["equity"] == 10_001


def test_persisted_notional_limit_rejects_intent(tmp_path):
    store = TradingStore(tmp_path / "trading.db")
    store.set_risk_limits("strategy:ma_btc", {"max_order_notional": 500})
    decision = ControlPlane(store).approve_intent(
        OrderIntent(
            strategy_instance_id="ma_btc",
            broker_profile_id="btc",
            symbol="BTC/USDT",
            current_qty=0,
            target_qty=0.02,
            mark_price=50_000,
        ),
        "strategy:ma_btc",
        current_equity=10_000,
    )
    assert not decision.approved
    assert "order notional" in decision.reasons[0]


def test_strategy_profile_round_trip(tmp_path):
    store = TradingStore(tmp_path / "trading.db")
    store.save_strategy_profile(
        profile_id="ma_btc",
        broker_id="crypto_paper",
        strategy_id="moving_average",
        enabled=True,
        config={"ma_window": 20},
    )
    assert store.strategy_profiles()[0]["config"]["ma_window"] == 20
