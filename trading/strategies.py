"""Broker-independent strategy registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from trading.research import (
    jit_liquidity_signal,
    momentum_signal,
    quiet_burst_momentum_signal,
    reversal_signal,
)
from trading.strategy import generate_signal, target_qty_from_notional


@dataclass(frozen=True)
class StrategyResult:
    strategy_id: str
    signal: str
    target_qty: float
    details: dict[str, float | str]


# Optional volume series for microstructure hypotheses (e.g. JIT liquidity).
StrategyFactory = Callable[..., StrategyResult]


def _signed_to_long_only(signed: float) -> str:
    """Map +1/-1 research signals onto the long-only paper engine."""
    return "BUY" if float(signed) > 0 else "SELL"


def moving_average(
    closes: pd.Series,
    price: float,
    parameters: dict[str, float],
    volume: pd.Series | None = None,
) -> StrategyResult:
    _ = volume
    window = int(parameters.get("window", parameters.get("lookback", 20)))
    notional = float(parameters.get("notional", 1_000))
    signal = generate_signal(closes, window=window)
    return StrategyResult(
        strategy_id="moving_average",
        signal=signal,
        target_qty=target_qty_from_notional(signal, notional, price),
        details={
            "window": window,
            "notional": notional,
            "last_close": float(closes.iloc[-1]),
            "moving_average": float(closes.rolling(window).mean().iloc[-1]),
        },
    )


def momentum(
    closes: pd.Series,
    price: float,
    parameters: dict[str, float],
    volume: pd.Series | None = None,
) -> StrategyResult:
    """Course momentum: long if past lookback return > 0, else flat."""
    _ = volume
    lookback = int(parameters.get("lookback", parameters.get("window", 48)))
    notional = float(parameters.get("notional", 1_000))
    if len(closes) <= lookback:
        raise ValueError(f"Need > {lookback} bars for momentum, got {len(closes)}")
    past_ret = float(closes.iloc[-1] / closes.iloc[-1 - lookback] - 1.0)
    signal = _signed_to_long_only(1.0 if past_ret > 0 else -1.0)
    return StrategyResult(
        strategy_id="momentum",
        signal=signal,
        target_qty=target_qty_from_notional(signal, notional, price),
        details={
            "lookback": lookback,
            "notional": notional,
            "past_return": past_ret,
            "last_close": float(closes.iloc[-1]),
        },
    )


def reversal(
    closes: pd.Series,
    price: float,
    parameters: dict[str, float],
    volume: pd.Series | None = None,
) -> StrategyResult:
    """Course reversal: fade the past lookback return (long-only: buy dips)."""
    _ = volume
    lookback = int(parameters.get("lookback", parameters.get("window", 1)))
    notional = float(parameters.get("notional", 1_000))
    if len(closes) <= lookback:
        raise ValueError(f"Need > {lookback} bars for reversal, got {len(closes)}")
    past_ret = float(closes.iloc[-1] / closes.iloc[-1 - lookback] - 1.0)
    signal = _signed_to_long_only(-1.0 if past_ret > 0 else 1.0)
    return StrategyResult(
        strategy_id="reversal",
        signal=signal,
        target_qty=target_qty_from_notional(signal, notional, price),
        details={
            "lookback": lookback,
            "notional": notional,
            "past_return": past_ret,
            "last_close": float(closes.iloc[-1]),
        },
    )


def jit_liquidity(
    closes: pd.Series,
    price: float,
    parameters: dict[str, float],
    volume: pd.Series | None = None,
) -> StrategyResult:
    """
    Just-in-time liquidity fade (long-only):
    after a volume spike + extreme move, buy if the spike was a selloff.
    """
    if volume is None:
        raise ValueError("jit_liquidity requires volume series")
    notional = float(parameters.get("notional", 1_000))
    vol_window = int(parameters.get("vol_window", 48))
    vol_mult = float(parameters.get("vol_mult", 3.0))
    hold_bars = int(parameters.get("hold_bars", 3))
    move_quantile = float(parameters.get("move_quantile", 0.90))

    signed = jit_liquidity_signal(
        closes,
        volume,
        vol_window=vol_window,
        vol_mult=vol_mult,
        hold_bars=hold_bars,
        move_quantile=move_quantile,
    )
    last = float(signed.iloc[-1])
    signal = _signed_to_long_only(last) if last != 0 else "SELL"
    # If no active JIT event, stay flat (SELL in long-only engine).
    if last == 0:
        signal = "SELL"
    return StrategyResult(
        strategy_id="jit_liquidity",
        signal=signal,
        target_qty=target_qty_from_notional(signal, notional, price),
        details={
            "notional": notional,
            "vol_window": vol_window,
            "vol_mult": vol_mult,
            "hold_bars": hold_bars,
            "signed_signal": last,
            "last_close": float(closes.iloc[-1]),
            "last_volume": float(volume.iloc[-1]),
        },
    )


def quiet_burst(
    closes: pd.Series,
    price: float,
    parameters: dict[str, float],
    volume: pd.Series | None = None,
) -> StrategyResult:
    """H7: after quiet tape, ride a volume burst in the move's direction (long-only)."""
    if volume is None:
        raise ValueError("quiet_burst requires volume series")
    notional = float(parameters.get("notional", 1_000))
    quiet_window = int(parameters.get("quiet_window", 24))
    burst_mult = float(parameters.get("burst_mult", 2.0))
    mom_lookback = int(parameters.get("mom_lookback", parameters.get("lookback", 3)))
    hold_bars = int(parameters.get("hold_bars", 4))

    signed = quiet_burst_momentum_signal(
        closes,
        volume,
        quiet_window=quiet_window,
        burst_mult=burst_mult,
        mom_lookback=mom_lookback,
        hold_bars=hold_bars,
    )
    last = float(signed.iloc[-1])
    signal = _signed_to_long_only(last) if last > 0 else "SELL"
    return StrategyResult(
        strategy_id="quiet_burst",
        signal=signal,
        target_qty=target_qty_from_notional(signal, notional, price),
        details={
            "notional": notional,
            "quiet_window": quiet_window,
            "burst_mult": burst_mult,
            "mom_lookback": mom_lookback,
            "hold_bars": hold_bars,
            "signed_signal": last,
            "last_close": float(closes.iloc[-1]),
            "last_volume": float(volume.iloc[-1]),
        },
    )


def ensemble(
    closes: pd.Series,
    price: float,
    parameters: dict[str, float],
    volume: pd.Series | None = None,
) -> StrategyResult:
    """
    Weighted ensemble of momentum / reversal / quiet_burst (long-only).

    Parameters:
      w_momentum, w_reversal, w_quiet_burst — relative weights (need not sum to 1)
      mom_lookback, rev_lookback — component horizons
    """
    if volume is None:
        raise ValueError("ensemble requires volume series")
    notional = float(parameters.get("notional", 1_000))
    mom_lb = int(parameters.get("mom_lookback", parameters.get("lookback", 48)))
    rev_lb = int(parameters.get("rev_lookback", 1))
    weights = {
        "momentum": float(parameters.get("w_momentum", 0.70)),
        "reversal": float(parameters.get("w_reversal", 0.10)),
        "quiet_burst": float(parameters.get("w_quiet_burst", 0.20)),
    }
    total = sum(max(0.0, w) for w in weights.values())
    if total <= 0:
        raise ValueError("ensemble weights must be positive in aggregate")

    components = {
        "momentum": float(momentum_signal(closes, mom_lb).iloc[-1]),
        "reversal": float(reversal_signal(closes, rev_lb).iloc[-1]),
        "quiet_burst": float(
            quiet_burst_momentum_signal(
                closes,
                volume,
                burst_mult=float(parameters.get("burst_mult", 3.0)),
                hold_bars=int(parameters.get("hold_bars", 4)),
                mom_lookback=int(parameters.get("burst_mom_lookback", 3)),
            ).iloc[-1]
        ),
    }
    score = sum(components[name] * (max(0.0, weights[name]) / total) for name in components)
    signal = _signed_to_long_only(score) if score != 0 else "SELL"
    if score <= 0:
        signal = "SELL"
    return StrategyResult(
        strategy_id="ensemble",
        signal=signal,
        target_qty=target_qty_from_notional(signal, notional, price),
        details={
            "notional": notional,
            "score": score,
            "w_momentum": weights["momentum"],
            "w_reversal": weights["reversal"],
            "w_quiet_burst": weights["quiet_burst"],
            "comp_momentum": components["momentum"],
            "comp_reversal": components["reversal"],
            "comp_quiet_burst": components["quiet_burst"],
            "mom_lookback": mom_lb,
            "rev_lookback": rev_lb,
            "last_close": float(closes.iloc[-1]),
        },
    )


STRATEGIES: dict[str, StrategyFactory] = {
    "moving_average": moving_average,
    "momentum": momentum,
    "reversal": reversal,
    "jit_liquidity": jit_liquidity,
    "quiet_burst": quiet_burst,
    "ensemble": ensemble,
}


STRATEGY_DESCRIPTIONS: dict[str, str] = {
    "moving_average": (
        "Long-only trend filter: go long when price is above its simple moving average, "
        "otherwise stay flat. Baseline technical sleeve."
    ),
    "momentum": (
        "H1 continuation: go long when the lookback return is positive, otherwise flat. "
        "Designed for longer horizons (default 48 bars)."
    ),
    "reversal": (
        "H2 short-horizon mean reversion: go long after a down move over the lookback "
        "(buy the dip), otherwise flat. High turnover; sensitive to costs."
    ),
    "jit_liquidity": (
        "H4 just-in-time liquidity fade: after a volume spike plus an extreme price move, "
        "fade the move for a few bars (forced-flow / fire-sale story). Flat when inactive."
    ),
    "quiet_burst": (
        "H7 quiet-to-burst momentum: after a quiet volume regime, ride a volume burst in "
        "the direction of short-horizon momentum for a few bars. Sparse trades."
    ),
    "ensemble": (
        "Weighted blend of momentum, quiet_burst, and reversal. Score is a weighted average "
        "of component signs; long only if the score is positive. Defaults favor momentum."
    ),
}


def available_strategies() -> dict[str, str]:
    return dict(STRATEGY_DESCRIPTIONS)


def default_parameters(strategy_id: str) -> dict[str, float]:
    if strategy_id == "momentum":
        return {"lookback": 48.0, "notional": 1_000.0}
    if strategy_id == "reversal":
        return {"lookback": 1.0, "notional": 1_000.0}
    if strategy_id == "jit_liquidity":
        return {
            "vol_window": 48.0,
            "vol_mult": 3.0,
            "hold_bars": 3.0,
            "move_quantile": 0.90,
            "notional": 1_000.0,
        }
    if strategy_id == "quiet_burst":
        return {
            "quiet_window": 24.0,
            "burst_mult": 3.0,
            "mom_lookback": 3.0,
            "hold_bars": 4.0,
            "notional": 1_000.0,
        }
    if strategy_id == "ensemble":
        return {
            "w_momentum": 0.75,
            "w_reversal": 0.0,  # research: reversal hurts the blend after 20bps
            "w_quiet_burst": 0.25,
            "mom_lookback": 48.0,
            "rev_lookback": 1.0,
            "burst_mult": 3.0,
            "hold_bars": 4.0,
            "burst_mom_lookback": 3.0,
            "notional": 1_000.0,
        }
    return {"window": 20.0, "notional": 1_000.0}


def run_strategy(
    strategy_id: str,
    closes: pd.Series,
    price: float,
    parameters: dict[str, float],
    *,
    volume: pd.Series | None = None,
) -> StrategyResult:
    try:
        strategy = STRATEGIES[strategy_id]
    except KeyError as exc:
        raise ValueError(f"Unknown strategy: {strategy_id}") from exc
    return strategy(closes, price, parameters, volume)
