"""IBKR paper trading cycle (TWS / IB Gateway)."""

from __future__ import annotations

from trading.config import IBConfig, TradingConfig
from trading.controls import ControlPlane
from trading.data import get_historical_ohlcv, get_quote, timeframe_to_ib
from trading.domain import OrderIntent
from trading.execution import place_market_order, wait_for_fill
from trading.portfolio import get_position_qty, summarize_positions
from trading.risk import RiskManager
from trading.store import TradingStore
from trading.strategies import run_strategy

PAPER_PORTS = {7497, 4002}
LIVE_PORTS = {7496, 4001}


def _account_tag(ib, tag: str, currency: str = "USD") -> float | None:
    for row in ib.accountSummary():
        if row.tag == tag and (not currency or row.currency == currency):
            try:
                return float(row.value)
            except (TypeError, ValueError):
                return None
    return None


def _mark_price(ohlcv_close: float, quote: dict | None) -> float:
    if quote:
        for key in ("last", "close", "bid", "ask"):
            val = quote.get(key)
            if val is not None and val == val and float(val) > 0:  # not NaN
                return float(val)
    return float(ohlcv_close)


def _to_shares(qty: float) -> int:
    """Strategies emit asset units (notional/price); IBKR needs whole shares."""
    return int(round(qty))


def run_cycle(
    *,
    store: TradingStore | None = None,
    strategy_id: str = "moving_average",
    strategy_parameters: dict[str, float] | None = None,
    strategy_instance_id: str | None = None,
    broker_profile_id: str | None = None,
    risk_limits: dict[str, float] | None = None,
    symbol: str | None = None,
    timeframe: str = "1d",
    mode: str = "paper",
    ib_cfg: IBConfig | None = None,
    trading_cfg: TradingConfig | None = None,
    ib=None,
) -> dict:
    """
    One IBKR paper cycle: controls → data → strategy → risk → market order.

    Live ports are refused. Non-paper mode is refused. Requires TWS paper session
    unless a connected `ib` client is injected (tests).
    """
    store = store or TradingStore()
    ib_cfg = ib_cfg or IBConfig.from_env()
    trading_cfg = trading_cfg or TradingConfig.from_env()
    symbol = (symbol or trading_cfg.symbol).upper()
    strategy_instance_id = strategy_instance_id or strategy_id
    broker_profile_id = broker_profile_id or f"ibkr_paper:{symbol}"
    scope = f"strategy:{strategy_instance_id}"
    controls = ControlPlane(store)
    params = dict(strategy_parameters or {})
    if "notional" not in params:
        # Prefer share-count * rough notional if UI sent crypto-style notional already.
        params.setdefault("notional", float(trading_cfg.order_qty) * 100.0)

    if ib_cfg.port in LIVE_PORTS:
        result = {
            "mode": mode,
            "broker": "ibkr",
            "strategy_id": strategy_id,
            "strategy_instance_id": strategy_instance_id,
            "broker_profile_id": broker_profile_id,
            "symbol": symbol,
            "status": "blocked",
            "risk": [
                f"rejected: live port {ib_cfg.port}; paper only ({sorted(PAPER_PORTS)})"
            ],
            "fill": None,
            "portfolio": None,
        }
        store.audit("cycle_blocked", scope, result)
        return result

    if ib_cfg.port not in PAPER_PORTS:
        result = {
            "mode": mode,
            "broker": "ibkr",
            "strategy_id": strategy_id,
            "strategy_instance_id": strategy_instance_id,
            "broker_profile_id": broker_profile_id,
            "symbol": symbol,
            "status": "blocked",
            "risk": [f"rejected: unrecognized IB port {ib_cfg.port}"],
            "fill": None,
            "portfolio": None,
        }
        store.audit("cycle_blocked", scope, result)
        return result

    if mode != "paper":
        result = {
            "mode": mode,
            "broker": "ibkr",
            "strategy_id": strategy_id,
            "strategy_instance_id": strategy_instance_id,
            "broker_profile_id": broker_profile_id,
            "symbol": symbol,
            "status": "blocked",
            "risk": ["rejected: IBKR adapter accepts paper mode only"],
            "fill": None,
            "portfolio": None,
        }
        store.audit("cycle_blocked", scope, result)
        return result

    preflight = controls.preflight(
        requested_mode=mode,
        scope=scope,
        broker_scope=f"broker:{broker_profile_id}",
    )
    if not preflight.approved:
        result = {
            "mode": mode,
            "broker": "ibkr",
            "strategy_id": strategy_id,
            "strategy_instance_id": strategy_instance_id,
            "broker_profile_id": broker_profile_id,
            "symbol": symbol,
            "status": "blocked",
            "risk": preflight.reasons,
            "fill": None,
            "portfolio": None,
        }
        store.audit("cycle_blocked", scope, result)
        return result

    owns_connection = ib is None
    if owns_connection:
        from ib_async import IB

        ib = IB()
        try:
            ib.connect(ib_cfg.host, ib_cfg.port, clientId=ib_cfg.client_id)
        except Exception as exc:
            result = {
                "mode": mode,
                "broker": "ibkr",
                "strategy_id": strategy_id,
                "strategy_instance_id": strategy_instance_id,
                "broker_profile_id": broker_profile_id,
                "symbol": symbol,
                "status": "not_connected",
                "risk": [f"TWS/Gateway connection failed: {exc}"],
                "fill": None,
                "portfolio": None,
            }
            store.audit("cycle_blocked", scope, result)
            return result

    try:
        duration, bar_size = timeframe_to_ib(timeframe)
        ohlcv = get_historical_ohlcv(
            ib, symbol, duration=duration, bar_size=bar_size
        )
        closes = ohlcv["close"].astype(float)
        volume = ohlcv["volume"].astype(float).clip(lower=0)
        try:
            quote = get_quote(ib, symbol, wait_sec=1.5)
        except Exception:
            quote = None
        price = _mark_price(float(closes.iloc[-1]), quote)

        # Map UI notional ($) into a share target via strategy helpers.
        strategy = run_strategy(
            strategy_id,
            closes,
            price,
            params,
            volume=volume,
        )
        target_shares = float(_to_shares(strategy.target_qty))
        current = float(get_position_qty(ib, symbol))

        equity = _account_tag(ib, "NetLiquidation") or abs(current * price) + 1.0
        cash = _account_tag(ib, "TotalCashValue") or 0.0

        intent = OrderIntent(
            strategy_instance_id=strategy_instance_id,
            broker_profile_id=broker_profile_id,
            symbol=symbol,
            current_qty=current,
            target_qty=target_shares,
            mark_price=price,
        )
        intent_decision = controls.approve_intent(intent, scope, current_equity=equity)
        if not intent_decision.approved:
            result = {
                "mode": mode,
                "broker": "ibkr",
                "strategy_id": strategy_id,
                "strategy_instance_id": strategy_instance_id,
                "broker_profile_id": broker_profile_id,
                "symbol": symbol,
                "price": price,
                "signal": strategy.signal,
                "target_qty": target_shares,
                "current_qty": current,
                "delta": None,
                "status": "blocked",
                "risk": intent_decision.reasons,
                "fill": None,
                "portfolio": {
                    "equity": equity,
                    "cash": cash,
                    "positions": summarize_positions(ib),
                },
            }
            store.audit("risk_decision", scope, result)
            return result

        risk = RiskManager(
            max_position=(risk_limits or {}).get(
                "max_position", float(trading_cfg.max_position)
            ),
            max_order_size=(risk_limits or {}).get(
                "max_order_size", float(trading_cfg.max_order_size)
            ),
        )
        delta = risk.approve(
            symbol=symbol, current_qty=current, target_qty=target_shares
        )
        delta_shares = None if delta is None else int(round(delta))
        if delta_shares == 0:
            delta_shares = None
            risk.reasons.append("delta rounds to 0 shares")

        result = {
            "mode": mode,
            "broker": "ibkr",
            "strategy_id": strategy_id,
            "strategy_instance_id": strategy_instance_id,
            "broker_profile_id": broker_profile_id,
            "symbol": symbol,
            "price": price,
            "signal": strategy.signal,
            "strategy_details": strategy.details,
            "target_qty": target_shares,
            "current_qty": current,
            "delta": delta_shares,
            "status": "ok",
            "risk": list(risk.reasons),
            "fill": None,
            "portfolio": {
                "equity": equity,
                "cash": cash,
                "positions": summarize_positions(ib),
            },
        }

        if delta_shares is None:
            store.audit("risk_decision", scope, result)
            store.snapshot(
                broker="ibkr",
                strategy_id=strategy_instance_id,
                symbol=symbol,
                equity=equity,
                cash=cash,
                position_qty=current,
                mark_price=price,
                payload=result,
            )
            return result

        trade = place_market_order(ib, symbol, delta_shares)
        trade = wait_for_fill(ib, trade, timeout=15.0)
        status = trade.orderStatus
        result["fill"] = {
            "status": status.status,
            "filled": float(status.filled),
            "avg_price": float(status.avgFillPrice or 0.0),
            "side": "BUY" if delta_shares > 0 else "SELL",
            "qty": abs(delta_shares),
        }
        result["portfolio"] = {
            "equity": _account_tag(ib, "NetLiquidation") or equity,
            "cash": _account_tag(ib, "TotalCashValue") or cash,
            "positions": summarize_positions(ib),
        }
        result["current_qty"] = float(get_position_qty(ib, symbol))
        store.audit("order_filled", scope, result)
        store.snapshot(
            broker="ibkr",
            strategy_id=strategy_instance_id,
            symbol=symbol,
            equity=result["portfolio"]["equity"],
            cash=result["portfolio"]["cash"],
            position_qty=result["current_qty"],
            mark_price=price,
            payload=result,
        )
        return result
    finally:
        if owns_connection and ib is not None and ib.isConnected():
            ib.disconnect()


def probe_connection(ib_cfg: IBConfig | None = None) -> dict[str, str]:
    """Lightweight TWS paper connectivity check."""
    ib_cfg = ib_cfg or IBConfig.from_env()
    if ib_cfg.port in LIVE_PORTS:
        return {"status": "blocked", "detail": f"Live port {ib_cfg.port} refused"}
    if ib_cfg.port not in PAPER_PORTS:
        return {"status": "blocked", "detail": f"Unrecognized port {ib_cfg.port}"}
    from ib_async import IB

    ib = IB()
    try:
        ib.connect(ib_cfg.host, ib_cfg.port, clientId=ib_cfg.client_id + 50)
        accounts = ib.managedAccounts()
        ib.disconnect()
        return {
            "status": "ready",
            "detail": f"Connected to paper port {ib_cfg.port}; accounts={accounts}",
        }
    except Exception as exc:
        return {"status": "requires_tws", "detail": str(exc)}
