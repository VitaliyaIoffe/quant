"""One paper (or live) trading cycle for crypto."""

from __future__ import annotations

from trading.crypto.config import CryptoConfig
from trading.crypto.execution import PaperExecution
from trading.crypto.market import fetch_ohlcv, fetch_ticker_price, make_exchange
from trading.crypto.paper import load_portfolio, save_portfolio
from trading.controls import ControlPlane
from trading.domain import OrderIntent
from trading.risk import RiskManager
from trading.store import TradingStore
from trading.strategies import run_strategy


def _history_limit(
    cfg: CryptoConfig, strategy_parameters: dict[str, float] | None
) -> int:
    params = strategy_parameters or {}
    lookback = int(
        params.get(
            "lookback",
            params.get("window", params.get("vol_window", cfg.ma_window)),
        )
    )
    hold = int(params.get("hold_bars", 0))
    return max(lookback + hold + 25, cfg.ma_window + 5, 100)


def run_cycle(
    cfg: CryptoConfig | None = None,
    *,
    store: TradingStore | None = None,
    strategy_id: str = "moving_average",
    strategy_parameters: dict[str, float] | None = None,
    strategy_instance_id: str | None = None,
    broker_profile_id: str | None = None,
    risk_limits: dict[str, float] | None = None,
) -> dict:
    cfg = cfg or CryptoConfig.from_env()
    store = store or TradingStore()
    strategy_instance_id = strategy_instance_id or strategy_id
    broker_profile_id = broker_profile_id or f"{cfg.exchange_id}:{cfg.symbol}"
    scope = f"strategy:{strategy_instance_id}"
    controls = ControlPlane(store)
    preflight = controls.preflight(
        requested_mode=cfg.mode,
        scope=scope,
        broker_scope=f"broker:{broker_profile_id}",
    )

    if not preflight.approved:
        result = {
            "mode": cfg.mode,
            "broker": cfg.exchange_id,
            "strategy_id": strategy_id,
            "strategy_instance_id": strategy_instance_id,
            "broker_profile_id": broker_profile_id,
            "symbol": cfg.symbol,
            "status": "blocked",
            "risk": preflight.reasons,
            "fill": None,
            "portfolio": None,
        }
        store.audit("cycle_blocked", scope, result)
        return result

    if cfg.mode != "paper":
        raise SystemExit("This service accepts paper cycles only; live execution is disabled.")

    exchange = make_exchange(
        cfg.exchange_id,
    )

    ohlcv = fetch_ohlcv(
        exchange,
        cfg.symbol,
        timeframe=cfg.timeframe,
        limit=_history_limit(cfg, strategy_parameters),
    )
    closes = ohlcv["close"].astype(float)
    volume = ohlcv["volume"].astype(float)
    price = fetch_ticker_price(exchange, cfg.symbol)
    strategy = run_strategy(
        strategy_id,
        closes,
        price,
        strategy_parameters
        or {"window": cfg.ma_window, "notional": cfg.position_notional},
        volume=volume,
    )

    portfolio = load_portfolio(
        cfg.state_path,
        starting_cash=cfg.paper_cash,
        fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps,
    )

    current = portfolio.position(cfg.symbol)
    execution = PaperExecution(portfolio)
    intent = OrderIntent(
        strategy_instance_id=strategy_instance_id,
        broker_profile_id=broker_profile_id,
        symbol=cfg.symbol,
        current_qty=current,
        target_qty=strategy.target_qty,
        mark_price=price,
    )
    intent_decision = controls.approve_intent(
        intent,
        scope,
        current_equity=portfolio.equity({cfg.symbol: price}),
    )
    if not intent_decision.approved:
        result = {
            "mode": cfg.mode,
            "broker": cfg.exchange_id,
            "strategy_id": strategy_id,
            "strategy_instance_id": strategy_instance_id,
            "broker_profile_id": broker_profile_id,
            "symbol": cfg.symbol,
            "price": price,
            "signal": strategy.signal,
            "target_qty": strategy.target_qty,
            "current_qty": current,
            "delta": None,
            "risk": intent_decision.reasons,
            "fill": None,
            "portfolio": portfolio.summary({cfg.symbol: price}),
        }
        save_portfolio(cfg.state_path, portfolio)
        store.audit("risk_decision", scope, result)
        return result

    risk = RiskManager(
        max_position=(risk_limits or {}).get("max_position", cfg.max_position),
        max_order_size=(risk_limits or {}).get("max_order_size", cfg.max_order_size),
    )
    delta = risk.approve(
        symbol=cfg.symbol, current_qty=current, target_qty=strategy.target_qty
    )

    result = {
        "mode": cfg.mode,
        "broker": cfg.exchange_id,
        "strategy_id": strategy_id,
        "strategy_instance_id": strategy_instance_id,
        "broker_profile_id": broker_profile_id,
        "symbol": cfg.symbol,
        "price": price,
        "signal": strategy.signal,
        "strategy_details": strategy.details,
        "target_qty": strategy.target_qty,
        "current_qty": current,
        "delta": delta,
        "risk": list(risk.reasons),
        "fill": None,
        "portfolio": None,
    }

    if delta is None:
        result["portfolio"] = portfolio.summary({cfg.symbol: price})
        save_portfolio(cfg.state_path, portfolio)
        store.audit("risk_decision", scope, result)
        store.snapshot(
            broker=cfg.exchange_id,
            strategy_id=strategy_instance_id,
            symbol=cfg.symbol,
            equity=result["portfolio"]["equity"],
            cash=result["portfolio"]["cash"],
            position_qty=current,
            mark_price=price,
            payload=result,
        )
        return result

    fill = execution.execute(cfg.symbol, delta, price)
    result["fill"] = fill if isinstance(fill, dict) else fill.__dict__

    save_portfolio(cfg.state_path, portfolio)
    result["portfolio"] = portfolio.summary({cfg.symbol: price})
    store.audit("order_filled", scope, result)
    store.snapshot(
        broker=cfg.exchange_id,
        strategy_id=strategy_instance_id,
        symbol=cfg.symbol,
        equity=result["portfolio"]["equity"],
        cash=result["portfolio"]["cash"],
        position_qty=portfolio.position(cfg.symbol),
        mark_price=price,
        payload=result,
    )

    return result


def flatten_paper_position(
    cfg: CryptoConfig,
    *,
    store: TradingStore | None = None,
    strategy_instance_id: str = "manual_flatten",
) -> dict:
    """Explicit emergency exit for the local paper book; never works for live."""
    if cfg.mode != "paper":
        raise ValueError("Flatten is available only for paper portfolios")
    store = store or TradingStore()
    portfolio = load_portfolio(
        cfg.state_path,
        starting_cash=cfg.paper_cash,
        fee_bps=cfg.fee_bps,
        slippage_bps=cfg.slippage_bps,
    )
    current = portfolio.position(cfg.symbol)
    if abs(current) <= 1e-12:
        return {"status": "no_position", "symbol": cfg.symbol}
    exchange = make_exchange(cfg.exchange_id)
    price = fetch_ticker_price(exchange, cfg.symbol)
    fill = PaperExecution(portfolio).execute(cfg.symbol, -current, price)
    save_portfolio(cfg.state_path, portfolio)
    result = {
        "status": "flattened",
        "symbol": cfg.symbol,
        "fill": fill.__dict__,
        "portfolio": portfolio.summary({cfg.symbol: price}),
    }
    store.audit("paper_position_flattened", f"strategy:{strategy_instance_id}", result)
    return result
