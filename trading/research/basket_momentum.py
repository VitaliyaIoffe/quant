"""Point-in-time crypto basket momentum (Phase 0).

The original notebook ranked a fixed 10-coin list chosen with hindsight.
This module:

* builds a daily universe from coins that were liquid *at that rebalance*;
* applies a volume-scaled cost model from the first backtest;
* selects lookback / K / rebalance / trend-filter on rolling train windows;
* reports a stitched out-of-sample Sharpe used as the Phase 0 gate.

USD volume on Binance spot is the market-cap proxy. Fully delisted names are
still missing from an active-listings pull; that leftover survivorship is
flagged in the summary rather than hidden.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from trading.research import BPS, PerfReport, performance_metrics


DAILY_PERIODS = 365
GATE_OOS_SHARPE = 0.30
ADV_WINDOW = 30
DEFAULT_UNIVERSE_N = 20
MIN_ADV_USD = 50_000.0
FEE_BPS = 10.0
SLIP_REF_BPS = 26.0  # ~36 bps all-in at the reference ADV (TWSQ-like)
MIN_COST_BPS = 20.0
MAX_COST_BPS = 200.0
BIASED_UNIVERSE = [
    "BTC/USDT",
    "ETH/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "ADA/USDT",
    "DOGE/USDT",
    "LTC/USDT",
    "LINK/USDT",
    "DOT/USDT",
    "SOL/USDT",
]
STABLE_BASES = {
    "USDC",
    "BUSD",
    "TUSD",
    "FDUSD",
    "DAI",
    "USDP",
    "USDD",
    "USD1",
    "USDE",
    "PYUSD",
    "EUR",
    "EURI",
    "AEUR",
    "UST",
    "USTC",
    "PAXG",
    "WBTC",
    "WETH",
    "WBETH",
    "BFUSD",
    "BNSOL",
    "RLUSD",
    "USDS",
    "XUSD",
    "USD1",
    "U",
    "KGST",
    "RWUSD",
}
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")
# Names that were large and later faded; include if Binance still serves klines.
EXTRA_HISTORICAL_BASES = (
    "LUNA",
    "LUNC",
    "FTT",
    "SRM",
    "RAY",
    "WAVES",
    "TOMO",
    "OCEAN",
    "AGIX",
    "FTM",
    "MATIC",
    "AXS",
    "SAND",
    "MANA",
    "APE",
    "SHIB",
    "AVAX",
    "ATOM",
    "NEAR",
    "ICP",
    "FIL",
    "ETC",
    "XLM",
    "ALGO",
    "AAVE",
    "UNI",
    "MKR",
    "EOS",
    "BCH",
    "TRX",
    "APT",
    "ARB",
    "OP",
    "SUI",
    "SEI",
    "INJ",
    "TIA",
    "PEPE",
    "WLD",
    "RUNE",
    "HBAR",
)


@dataclass(frozen=True)
class BasketParams:
    lookback: int = 90
    top_k: int = 3
    rebal_days: int = 14
    trend_filter: bool = True

    def label(self) -> str:
        tf = "trend" if self.trend_filter else "raw"
        return f"lb{self.lookback}_k{self.top_k}_rebal{self.rebal_days}_{tf}"


DEFAULT_GRID: tuple[BasketParams, ...] = tuple(
    BasketParams(lookback=lb, top_k=k, rebal_days=rd, trend_filter=tf)
    for lb in (30, 60, 90)
    for k in (3, 5)
    for rd in (7, 14)
    for tf in (True, False)
)


@dataclass
class BasketBacktest:
    net_ret: pd.Series
    gross_ret: pd.Series
    cost_ret: pd.Series
    turnover: pd.Series
    weights: pd.DataFrame
    universe: pd.DataFrame
    cost_bps: pd.DataFrame
    liquidity_tier: pd.DataFrame
    report: PerfReport
    params: BasketParams

    @property
    def equity(self) -> pd.Series:
        return (1.0 + self.net_ret.fillna(0.0)).cumprod()


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame
    oos_net: pd.Series
    oos_gross: pd.Series
    oos_cost: pd.Series
    chosen: list[BasketParams] = field(default_factory=list)
    oos_report: PerfReport | None = None
    gate_passed: bool = False


def daily_sharpe(returns: pd.Series, periods_per_year: float = DAILY_PERIODS) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    sigma = float(r.std(ddof=0))
    if sigma < 1e-18:
        return float("nan")
    return float(r.mean() / sigma * np.sqrt(periods_per_year))


def is_crypto_base(base: str) -> bool:
    """Drop stables, wrappers, leveraged tokens, and non-ASCII ticker noise."""
    if not base.isascii() or not base.replace("1000", "").isalnum():
        return False
    if base in STABLE_BASES:
        return False
    if base.endswith(LEVERAGED_SUFFIXES):
        return False
    return True


def is_spot_usdt_candidate(symbol: str, market: dict) -> bool:
    if not market.get("spot", False):
        return False
    if market.get("quote") != "USDT":
        return False
    base = str(market.get("base") or symbol.split("/")[0])
    if not is_crypto_base(base):
        return False
    if not market.get("active", True) and symbol not in {f"{b}/USDT" for b in EXTRA_HISTORICAL_BASES}:
        return False
    return True


def drop_non_crypto_columns(closes: pd.DataFrame, volume: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keep = [c for c in closes.columns if is_crypto_base(str(c).split("/")[0])]
    return closes[keep], volume.reindex(columns=keep)


def list_spot_usdt_symbols(exchange, extra_bases: Iterable[str] = EXTRA_HISTORICAL_BASES) -> list[str]:
    markets = exchange.load_markets()
    symbols = [s for s, m in markets.items() if is_spot_usdt_candidate(s, m)]
    for base in extra_bases:
        candidate = f"{base}/USDT"
        if candidate not in symbols and candidate in markets:
            symbols.append(candidate)
    return sorted(set(symbols))


def fetch_daily_ohlcv(
    exchange,
    symbol: str,
    start: str = "2021-01-01",
) -> pd.DataFrame:
    since = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    rows: list[list] = []
    while True:
        raw = exchange.fetch_ohlcv(symbol, timeframe="1d", since=since, limit=1000)
        if not raw:
            break
        rows.extend(raw)
        since = int(raw[-1][0]) + 1
        if len(raw) < 1000:
            break
    if not rows:
        raise RuntimeError(f"No daily OHLCV for {symbol}")
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp")[["close", "volume"]].astype(float)


def panel_from_symbol_frames(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    closes = pd.concat({sym: df["close"] for sym, df in frames.items()}, axis=1).sort_index()
    volume = pd.concat({sym: df["volume"] for sym, df in frames.items()}, axis=1).reindex(closes.index)
    closes.columns = [str(c) for c in closes.columns]
    volume.columns = [str(c) for c in volume.columns]
    return closes, volume


def dollar_volume(closes: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    return closes.mul(volume.reindex_like(closes))


def trailing_adv(dvol: pd.DataFrame, window: int = ADV_WINDOW) -> pd.DataFrame:
    min_periods = max(5, window // 2)
    return dvol.rolling(window, min_periods=min_periods).mean()


def point_in_time_universe(
    adv: pd.DataFrame,
    *,
    universe_n: int = DEFAULT_UNIVERSE_N,
    min_adv_usd: float = MIN_ADV_USD,
) -> pd.DataFrame:
    """Boolean membership: top ``universe_n`` by trailing USD volume that day."""
    eligible = adv.where(adv >= min_adv_usd)
    ranks = eligible.rank(axis=1, ascending=False, method="first")
    return ranks.le(universe_n) & eligible.notna()


def liquidity_tiers(adv: pd.DataFrame, universe: pd.DataFrame, n_tiers: int = 5) -> pd.DataFrame:
    """Quintiles inside the PIT universe; 1 = most liquid, 5 = least."""

    def _row(row: pd.Series) -> pd.Series:
        mask = universe.loc[row.name].fillna(False).astype(bool)
        vals = row.where(mask)
        scored = vals.dropna()
        if scored.empty:
            return pd.Series(np.nan, index=row.index)
        try:
            labels = pd.qcut(
                scored.rank(method="first"),
                q=min(n_tiers, scored.nunique()),
                labels=False,
                duplicates="drop",
            )
        except ValueError:
            labels = pd.Series(0, index=scored.index)
        # qcut 0 = lowest ADV = least liquid. Flip so 1 is most liquid.
        n = int(labels.max()) + 1 if len(labels) else 1
        flipped = n - labels
        out = pd.Series(np.nan, index=row.index)
        out.loc[flipped.index] = flipped.astype(float)
        return out

    return adv.apply(_row, axis=1)


def cost_bps_from_adv(
    adv: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    fee_bps: float = FEE_BPS,
    slip_ref_bps: float = SLIP_REF_BPS,
    min_bps: float = MIN_COST_BPS,
    max_bps: float = MAX_COST_BPS,
) -> pd.DataFrame:
    """Higher USD-volume coins cost less; ~36 bps at the universe median ADV."""
    univ_adv = adv.where(universe)
    ref = univ_adv.median(axis=1)
    ratio = ref.to_numpy()[:, None] / adv.replace(0.0, np.nan).to_numpy()
    slip = slip_ref_bps * np.sqrt(np.clip(ratio, 1e-6, 100.0))
    cost = pd.DataFrame(fee_bps + slip, index=adv.index, columns=adv.columns)
    return cost.clip(lower=min_bps, upper=max_bps).where(adv.notna())


def _rebalance_mask(index: pd.DatetimeIndex, rebal_days: int) -> pd.Series:
    seq = np.arange(len(index))
    return pd.Series(seq % int(rebal_days) == 0, index=index)


def target_weights(
    closes: pd.DataFrame,
    universe: pd.DataFrame,
    params: BasketParams,
) -> pd.DataFrame:
    mom = closes.pct_change(params.lookback)
    scores = mom.where(universe)
    if params.trend_filter:
        scores = scores.where(scores > 0)
    ranks = scores.rank(axis=1, ascending=False, method="first")
    picks = ranks.le(params.top_k) & scores.notna()
    raw = picks.astype(float) * (1.0 / params.top_k)
    on_rebal = _rebalance_mask(closes.index, params.rebal_days)
    stepped = raw.where(on_rebal, np.nan)
    return stepped.ffill().fillna(0.0)


def run_basket_backtest(
    closes: pd.DataFrame,
    volume: pd.DataFrame,
    params: BasketParams,
    *,
    universe_n: int = DEFAULT_UNIVERSE_N,
    adv_window: int = ADV_WINDOW,
    min_adv_usd: float = MIN_ADV_USD,
    static_universe: list[str] | None = None,
    periods_per_year: float = DAILY_PERIODS,
    compute_tiers: bool = True,
) -> BasketBacktest:
    dvol = dollar_volume(closes, volume)
    adv = trailing_adv(dvol, window=adv_window)
    if static_universe is None:
        universe = point_in_time_universe(adv, universe_n=universe_n, min_adv_usd=min_adv_usd)
    else:
        universe = pd.DataFrame(False, index=closes.index, columns=closes.columns)
        keep = [c for c in static_universe if c in universe.columns]
        if keep:
            universe[keep] = closes[keep].notna()

    weights = target_weights(closes, universe, params)
    asset_ret = closes.pct_change().fillna(0.0)
    pos = weights.shift(1).fillna(0.0)
    gross = pos.mul(asset_ret).sum(axis=1)
    delta = pos.diff().abs()
    delta.iloc[0] = pos.iloc[0].abs()
    cost_bps = cost_bps_from_adv(adv, universe)
    cost = delta.mul(cost_bps * BPS).sum(axis=1)
    net = gross - cost
    turnover = delta.sum(axis=1)
    if compute_tiers:
        tiers = liquidity_tiers(adv, universe)
    else:
        tiers = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
    report = performance_metrics(
        net,
        asset_ret.mean(axis=1),
        turnover=turnover,
        periods_per_year=periods_per_year,
    )
    return BasketBacktest(
        net_ret=net.rename("net_ret"),
        gross_ret=gross.rename("gross_ret"),
        cost_ret=cost.rename("cost_ret"),
        turnover=turnover.rename("turnover"),
        weights=weights,
        universe=universe,
        cost_bps=cost_bps,
        liquidity_tier=tiers,
        report=report,
        params=params,
    )


def equal_weight_pit_buyhold(
    closes: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    universe_n: int = DEFAULT_UNIVERSE_N,
    adv_window: int = ADV_WINDOW,
    min_adv_usd: float = MIN_ADV_USD,
    rebal_days: int = 14,
) -> pd.Series:
    """Equal-weight the PIT universe; cash if fewer than two names."""
    adv = trailing_adv(dollar_volume(closes, volume), window=adv_window)
    universe = point_in_time_universe(adv, universe_n=universe_n, min_adv_usd=min_adv_usd)
    n = universe.sum(axis=1).replace(0.0, np.nan)
    raw = universe.astype(float).div(n, axis=0)
    on_rebal = _rebalance_mask(closes.index, rebal_days)
    weights = raw.where(on_rebal, np.nan).ffill().fillna(0.0)
    pos = weights.shift(1).fillna(0.0)
    return pos.mul(closes.pct_change().fillna(0.0)).sum(axis=1).rename("ew_pit_bh")


def _sharpe_on(returns: pd.Series, start, end) -> float:
    return daily_sharpe(returns.loc[(returns.index >= start) & (returns.index < end)])


def select_params_on_train(
    closes: pd.DataFrame,
    volume: pd.DataFrame,
    train_start,
    train_end,
    grid: Iterable[BasketParams] = DEFAULT_GRID,
    **backtest_kwargs,
) -> tuple[BasketParams, float]:
    best: BasketParams | None = None
    best_sharpe = -np.inf
    for params in grid:
        bt = run_basket_backtest(
            closes, volume, params, compute_tiers=False, **backtest_kwargs
        )
        sharpe = _sharpe_on(bt.net_ret, train_start, train_end)
        if np.isnan(sharpe):
            continue
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best = params
    if best is None:
        raise RuntimeError("No finite train Sharpe in the parameter grid")
    return best, float(best_sharpe)


def walk_forward_basket(
    closes: pd.DataFrame,
    volume: pd.DataFrame,
    *,
    train_days: int = 730,
    test_days: int = 182,
    step_days: int | None = None,
    grid: Iterable[BasketParams] = DEFAULT_GRID,
    gate: float = GATE_OOS_SHARPE,
    **backtest_kwargs,
) -> WalkForwardResult:
    step = step_days or test_days
    index = closes.index
    train_delta = pd.Timedelta(days=int(train_days))
    test_delta = pd.Timedelta(days=int(test_days))
    step_delta = pd.Timedelta(days=int(step))
    rows = []
    chosen: list[BasketParams] = []
    oos_net_parts: list[pd.Series] = []
    oos_gross_parts: list[pd.Series] = []
    oos_cost_parts: list[pd.Series] = []
    train_start = index[0]
    fold = 0
    while True:
        train_end = train_start + train_delta
        test_end = min(train_end + test_delta, index[-1] + pd.Timedelta(days=1))
        if train_end >= index[-1] or (index < train_end).sum() < 60:
            break
        oos_index = index[(index >= train_end) & (index < test_end)]
        if oos_index.empty:
            break
        params, is_sharpe = select_params_on_train(
            closes, volume, train_start, train_end, grid=grid, **backtest_kwargs
        )
        bt = run_basket_backtest(
            closes, volume, params, compute_tiers=False, **backtest_kwargs
        )
        oos_mask = (bt.net_ret.index >= train_end) & (bt.net_ret.index < test_end)
        oos_net = bt.net_ret.loc[oos_mask]
        fold += 1
        rows.append(
            {
                "fold": fold,
                "train_start": pd.Timestamp(train_start),
                "train_end": pd.Timestamp(train_end),
                "test_end": pd.Timestamp(test_end),
                "params": params.label(),
                "lookback": params.lookback,
                "top_k": params.top_k,
                "rebal_days": params.rebal_days,
                "trend_filter": params.trend_filter,
                "is_sharpe": is_sharpe,
                "oos_sharpe": daily_sharpe(oos_net),
                "oos_days": int(oos_net.count()),
                "oos_total_return": float((1.0 + oos_net).prod() - 1.0),
            }
        )
        chosen.append(params)
        oos_net_parts.append(oos_net)
        oos_gross_parts.append(bt.gross_ret.loc[oos_mask])
        oos_cost_parts.append(bt.cost_ret.loc[oos_mask])
        train_start = train_start + step_delta

    folds = pd.DataFrame(rows)
    if not oos_net_parts:
        empty = pd.Series(dtype=float)
        return WalkForwardResult(folds=folds, oos_net=empty, oos_gross=empty, oos_cost=empty)

    oos_net = pd.concat(oos_net_parts).sort_index()
    oos_net = oos_net[~oos_net.index.duplicated(keep="first")]
    oos_gross = pd.concat(oos_gross_parts).sort_index()
    oos_gross = oos_gross[~oos_gross.index.duplicated(keep="first")]
    oos_cost = pd.concat(oos_cost_parts).sort_index()
    oos_cost = oos_cost[~oos_cost.index.duplicated(keep="first")]
    oos_report = performance_metrics(
        oos_net,
        oos_gross,
        turnover=None,
        periods_per_year=DAILY_PERIODS,
    )
    # Gate uses the notebook Sharpe convention (mean/std * sqrt(365)).
    oos_sharpe = daily_sharpe(oos_net)
    oos_report.sharpe = oos_sharpe
    return WalkForwardResult(
        folds=folds,
        oos_net=oos_net,
        oos_gross=oos_gross,
        oos_cost=oos_cost,
        chosen=chosen,
        oos_report=oos_report,
        gate_passed=bool(oos_sharpe >= gate and np.isfinite(oos_sharpe)),
    )


def load_or_fetch_panel(
    exchange,
    symbols: list[str],
    *,
    start: str,
    cache_path: Path,
    max_symbols: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        payload = pd.read_pickle(cache_path)
        return payload["close"], payload["volume"]

    frames: dict[str, pd.DataFrame] = {}
    chosen = symbols[: max_symbols or len(symbols)]
    for i, symbol in enumerate(chosen, start=1):
        try:
            frames[symbol] = fetch_daily_ohlcv(exchange, symbol, start=start)
            print(f"[{i}/{len(chosen)}] {symbol}: {len(frames[symbol])} bars", flush=True)
        except Exception as exc:  # noqa: BLE001 — skip coins Binance will not serve
            print(f"[{i}/{len(chosen)}] {symbol}: skip ({exc})", flush=True)
    if not frames:
        raise RuntimeError("No symbols downloaded")
    closes, volume = panel_from_symbol_frames(frames)
    pd.to_pickle({"close": closes, "volume": volume}, cache_path)
    return closes, volume


def summarize_liquidity(bt: BasketBacktest) -> pd.DataFrame:
    held = bt.weights.gt(0)
    rows = []
    for ts in bt.weights.index[:: max(1, len(bt.weights) // 24)]:
        names = held.loc[ts]
        if not bool(names.any()):
            continue
        tiers = bt.liquidity_tier.loc[ts, names]
        rows.append(
            {
                "date": ts,
                "n_held": int(names.sum()),
                "mean_tier": float(tiers.mean()) if tiers.notna().any() else np.nan,
                "names": ",".join(sorted(names.index[names].map(lambda s: s.split("/")[0]))),
            }
        )
    return pd.DataFrame(rows)


def params_to_dict(params: BasketParams) -> dict:
    return asdict(params)
