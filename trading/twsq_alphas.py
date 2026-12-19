"""Ready-to-run alpha strategies for the supplied TWSQ framework.

The classes in this module deliberately use only TWSQ's public ``Alpha``
helpers: ``get_lastn_bars()``, ``get_pos()``, ``trade_to_target()``, and
``route()``.  That means the identical strategy class can be passed to
``run_backtest`` or ``run_live`` after TWSQ is installed.

All targets are expressed as a fixed quote-currency notional.  Strategies are
long-only by default because the supplied library's live broker does not
guarantee shorting support.  ``allow_short=True`` is useful for research with
TWSQ's backtester, but should not be enabled for a live run without confirming
the broker supports it.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd

try:  # Keep pure signal helpers importable when TWSQ is not installed locally.
    from twsq.alpha import Alpha
except ModuleNotFoundError:  # pragma: no cover - exercised only without TWSQ
    class Alpha:  # type: ignore[no-redef]
        """Placeholder that gives a clear error when a TWSQ alpha is created."""

        def __init__(self, *_: object, **__: object) -> None:
            raise ModuleNotFoundError(
                "TWSQ is required to instantiate these alphas. Install the supplied "
                "library first, for example: pip install -e /path/to/twsq"
            )


Direction = Literal[-1, 0, 1]


def sma_trend_direction(closes: pd.Series, fast_window: int, slow_window: int) -> Direction:
    """Return the trend direction from fast/slow simple moving averages."""
    if fast_window <= 0 or slow_window <= fast_window or len(closes) < slow_window:
        return 0
    fast = float(closes.iloc[-fast_window:].mean())
    slow = float(closes.iloc[-slow_window:].mean())
    return 1 if fast > slow else -1 if fast < slow else 0


def zscore_reversion_direction(
    closes: pd.Series,
    lookback: int,
    entry_z: float,
    exit_z: float,
    current_direction: Direction = 0,
) -> Direction:
    """Fade an extreme z-score and retain an open position until it normalizes."""
    if lookback < 2 or entry_z <= exit_z or len(closes) < lookback:
        return 0
    window = closes.iloc[-lookback:]
    sigma = float(window.std(ddof=0))
    if sigma == 0:
        return 0
    zscore = (float(window.iloc[-1]) - float(window.mean())) / sigma
    if zscore <= -entry_z:
        return 1
    if zscore >= entry_z:
        return -1
    if abs(zscore) <= exit_z:
        return 0
    return current_direction


def donchian_direction(closes: pd.Series, lookback: int) -> Direction:
    """Return a breakout direction using a channel that excludes the current bar."""
    if lookback < 1 or len(closes) < lookback + 1:
        return 0
    prior = closes.iloc[-lookback - 1 : -1]
    last = float(closes.iloc[-1])
    if last > float(prior.max()):
        return 1
    if last < float(prior.min()):
        return -1
    return 0


def volatility_regime_trend_direction(
    closes: pd.Series,
    fast_window: int,
    slow_window: int,
    volatility_window: int,
    minimum_volatility: float,
) -> Direction:
    """Follow SMA trend only when recent per-bar realized volatility is sufficient."""
    trend = sma_trend_direction(closes, fast_window, slow_window)
    if trend == 0 or volatility_window < 2 or len(closes) < volatility_window + 1:
        return 0
    realized_volatility = float(closes.pct_change().iloc[-volatility_window:].std(ddof=0))
    return trend if realized_volatility >= minimum_volatility else 0


class _TargetNotionalAlpha(Alpha):
    """Shared TWSQ adapter for converting directional signals to targets."""

    symbol: str
    quote: str
    notional: float
    allow_short: bool

    def prepare(
        self,
        symbol: str = "BTC/USD",
        notional: float = 1_000.0,
        allow_short: bool = False,
        quote: str = "USD",
        **_: object,
    ) -> None:
        if "/" not in symbol:
            raise ValueError("symbol must be in BASE/QUOTE form, e.g. BTC/USD")
        if notional <= 0:
            raise ValueError("notional must be positive")
        self.symbol = symbol
        self.quote = quote
        self.notional = float(notional)
        self.allow_short = bool(allow_short)

    @property
    def _base(self) -> str:
        return self.symbol.split("/", maxsplit=1)[0]

    def _closes(self, bars: int) -> pd.Series:
        frame = self.get_lastn_bars(self.symbol, bars, self.freq)
        if "close" not in frame:
            raise ValueError(f"TWSQ returned no close column for {self.symbol}")
        return pd.Series(frame["close"], dtype=float).dropna()

    def _current_direction(self) -> Direction:
        quantity = float(self.get_pos().get(self._base, 0.0))
        return 1 if quantity > 0 else -1 if quantity < 0 else 0

    def _trade_to_direction(self, direction: Direction) -> None:
        if direction < 0 and not self.allow_short:
            direction = 0
        price = float(self.get_current_price(self.symbol))
        if price <= 0:
            raise ValueError(f"Invalid current price for {self.symbol}: {price}")
        target_qty = direction * self.notional / price
        self.trade_to_target({self._base: target_qty}, quote=self.quote)
        self.route()


class SmaTrendAlpha(_TargetNotionalAlpha):
    """Trend-following alpha: hold a target long/short when fast SMA crosses slow SMA."""

    def prepare(
        self,
        fast_window: int = 20,
        slow_window: int = 80,
        **kwargs: object,
    ) -> None:
        super().prepare(**kwargs)
        if fast_window <= 0 or slow_window <= fast_window:
            raise ValueError("Require 0 < fast_window < slow_window")
        self.fast_window = int(fast_window)
        self.slow_window = int(slow_window)

    def rebalance(self) -> None:
        direction = sma_trend_direction(
            self._closes(self.slow_window), self.fast_window, self.slow_window
        )
        self._trade_to_direction(direction)


class ZScoreMeanReversionAlpha(_TargetNotionalAlpha):
    """Mean-reversion alpha: fade price deviations and exit near the rolling mean."""

    def prepare(
        self,
        lookback: int = 48,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        **kwargs: object,
    ) -> None:
        super().prepare(**kwargs)
        if lookback < 2 or entry_z <= exit_z:
            raise ValueError("Require lookback >= 2 and entry_z > exit_z")
        self.lookback = int(lookback)
        self.entry_z = float(entry_z)
        self.exit_z = float(exit_z)

    def rebalance(self) -> None:
        direction = zscore_reversion_direction(
            self._closes(self.lookback),
            self.lookback,
            self.entry_z,
            self.exit_z,
            self._current_direction(),
        )
        self._trade_to_direction(direction)


class VolatilityRegimeTrendAlpha(_TargetNotionalAlpha):
    """SMA trend alpha that trades only when realized volatility clears a floor."""

    def prepare(
        self,
        fast_window: int = 20,
        slow_window: int = 80,
        volatility_window: int = 20,
        minimum_volatility: float = 0.005,
        **kwargs: object,
    ) -> None:
        super().prepare(**kwargs)
        if fast_window <= 0 or slow_window <= fast_window:
            raise ValueError("Require 0 < fast_window < slow_window")
        if volatility_window < 2 or minimum_volatility < 0:
            raise ValueError("volatility_window must be >= 2 and minimum_volatility >= 0")
        self.fast_window = int(fast_window)
        self.slow_window = int(slow_window)
        self.volatility_window = int(volatility_window)
        self.minimum_volatility = float(minimum_volatility)

    def rebalance(self) -> None:
        direction = volatility_regime_trend_direction(
            self._closes(max(self.slow_window, self.volatility_window + 1)),
            self.fast_window,
            self.slow_window,
            self.volatility_window,
            self.minimum_volatility,
        )
        self._trade_to_direction(direction)


class DonchianBreakoutAlpha(_TargetNotionalAlpha):
    """Breakout alpha: enter on a new N-bar high/low and otherwise retain its target."""

    def prepare(self, lookback: int = 55, **kwargs: object) -> None:
        super().prepare(**kwargs)
        if lookback < 1:
            raise ValueError("lookback must be positive")
        self.lookback = int(lookback)

    def rebalance(self) -> None:
        signal = donchian_direction(self._closes(self.lookback + 1), self.lookback)
        direction = signal if signal else self._current_direction()
        self._trade_to_direction(direction)


class BasketTrendAlpha(Alpha):
    """Multi-coin long/flat trend book for TWSQ (research idea: multi-horizon trend).

    Each rebalance pulls trailing daily bars for every symbol and calls the
    same ``trend_weights`` used by the vectorised research, so TWSQ results
    and journal results come from one signal implementation. The book is a
    fixed ``capital`` in the quote currency (no compounding), so daily
    returns are ``pnl.diff() / capital``.
    """

    def prepare(
        self,
        symbols: tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT",
                                    "DOGE/USDT", "ADA/USDT", "LINK/USDT", "AVAX/USDT", "LTC/USDT"),
        capital: float = 10_000.0,
        quote: str = "USDT",
        min_trade_usd: float = 25.0,
        **params: object,
    ) -> None:
        from trading.research.candidates import TrendParams

        self.symbols = tuple(symbols)
        self.capital = float(capital)
        self.quote = quote
        self.min_trade_usd = float(min_trade_usd)
        fields = TrendParams.__dataclass_fields__
        kw = {k: v for k, v in params.items() if k in fields}
        if "lookbacks" in kw:
            kw["lookbacks"] = tuple(kw["lookbacks"])
        self.params = TrendParams(**{**kw, "universe_n": min(int(kw.get("universe_n", 20)), len(self.symbols))})
        self.n_bars = max(self.params.lookbacks) + self.params.port_vol_window + 35
        self._step = 0

    def _panel(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        closes, volume = {}, {}
        for sym in self.symbols:
            try:
                bars = self.get_lastn_bars(sym, self.n_bars, "1d")
            except Exception:  # noqa: BLE001 - symbol not listed yet at this date
                continue
            if bars is None or len(bars) == 0:
                continue
            closes[sym] = bars["close"].astype(float)
            volume[sym] = bars["volume"].astype(float)
        return pd.DataFrame(closes), pd.DataFrame(volume)

    def rebalance(self) -> None:
        from trading.research.basket_momentum import dollar_volume, point_in_time_universe, trailing_adv
        from trading.research.candidates import TrendParams, trend_weights

        step = self._step
        self._step += 1
        if step % self.params.rebal_days:
            return
        closes, volume = self._panel()
        if closes.empty or len(closes) < max(self.params.lookbacks) + 1:
            return
        adv = trailing_adv(dollar_volume(closes, volume))
        universe = point_in_time_universe(adv, universe_n=self.params.universe_n, min_adv_usd=1e6)
        # rebalance cadence is handled here, so ask for the raw daily target
        p = TrendParams(**{**self.params.to_dict(), "rebal_days": 1, "buffer": 0.0})
        target_w = trend_weights(closes, universe, p).iloc[-1]

        pos = self.get_pos()
        target = {}
        for sym in self.symbols:
            base = sym.split("/")[0]
            w = float(target_w.get(sym, 0.0))
            price = float(closes[sym].iloc[-1]) if sym in closes else 0.0
            if price <= 0:
                continue
            tgt_qty = w * self.capital / price
            cur_qty = float(pos.get(base, 0.0))
            delta_usd = abs(tgt_qty - cur_qty) * price
            if delta_usd >= max(self.min_trade_usd, self.params.buffer * self.capital) or (
                tgt_qty == 0 and cur_qty != 0
            ):
                target[base] = tgt_qty
        if target:
            self.trade_to_target(target, quote=self.quote)
            self.route()
