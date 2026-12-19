"""Tests for alerting and comparison save/load."""

from __future__ import annotations

from pathlib import Path

from trading.alerts import emit_alert, recent_alerts
from trading.controls import ControlPlane
from trading.domain import OrderIntent
from trading.store import TradingStore


def test_emit_alert_writes_log(tmp_path: Path, monkeypatch):
    log = tmp_path / "alerts.log"
    monkeypatch.setenv("ALERTS_LOG_PATH", str(log))
    emit_alert(event="test", message="hello", severity="warning", scope="global")
    rows = recent_alerts(path=log)
    assert rows and rows[0]["event"] == "test"
    assert rows[0]["message"] == "hello"


def test_kill_switch_emits_alert(tmp_path: Path, monkeypatch):
    log = tmp_path / "alerts.log"
    monkeypatch.setenv("ALERTS_LOG_PATH", str(log))
    store = TradingStore(path=tmp_path / "t.db")
    ControlPlane(store).arm_kill_switch("unit test")
    events = [r["event"] for r in recent_alerts(path=log)]
    assert "kill_switch_armed" in events


def test_daily_loss_emits_alert(tmp_path: Path, monkeypatch):
    log = tmp_path / "alerts.log"
    monkeypatch.setenv("ALERTS_LOG_PATH", str(log))
    store = TradingStore(path=tmp_path / "t.db")
    store.set_risk_limits("strategy:s1", {"max_daily_loss": 100.0})
    store.snapshot(
        broker="crypto",
        strategy_id="s1",
        symbol="BTC/USDT",
        equity=10_000.0,
        cash=10_000.0,
        position_qty=0.0,
        mark_price=1.0,
        payload={},
    )
    intent = OrderIntent(
        strategy_instance_id="s1",
        broker_profile_id="p",
        symbol="BTC/USDT",
        current_qty=0.0,
        target_qty=0.1,
        mark_price=50_000.0,
    )
    decision = ControlPlane(store).approve_intent(
        intent, "strategy:s1", current_equity=9_800.0
    )
    assert not decision.approved
    assert any("daily loss" in r for r in decision.reasons)
    assert any(r["event"] == "daily_loss_limit" for r in recent_alerts(path=log))


def test_comparison_save_load(tmp_path: Path):
    store = TradingStore(path=tmp_path / "t.db")
    path = store.save_comparison(
        "btc_1h",
        {
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "best_weights": {"momentum": 0.75},
            "metrics": [{"strategy": "momentum", "sharpe": 1.2}],
            "equity_long": [],
        },
    )
    assert path.exists()
    listed = store.list_comparisons()
    assert listed and listed[0]["name"] == "btc_1h"
    loaded = store.load_comparison("btc_1h")
    assert loaded["best_weights"]["momentum"] == 0.75
