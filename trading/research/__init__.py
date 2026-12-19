"""Research helpers for unconstrained crypto stat-arb backtests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


BPS = 1e-4
DEFAULT_MARKET_COST_BPS = 20.0  # 7 commission + 13 slippage (course assumption)


@dataclass
class PerfReport:
    total_return: float
    ann_return: float
    ann_vol: float
    sharpe: float
    max_drawdown: float
    alpha: float
    beta: float
    n_trades: int
    turnover: float


def fetch_ohlcv_paginated(
    exchange,
    symbol: str,
    timeframe: str = "1h",
    *,
    limit_per_call: int = 1000,
    max_bars: int = 3000,
) -> pd.DataFrame:
    """Pull more history than a single CCXT call usually returns."""
    since = None
    frames: list[pd.DataFrame] = []
    remaining = max_bars

    while remaining > 0:
        batch = min(limit_per_call, remaining)
        raw = exchange.fetch_ohlcv(
            symbol, timeframe=timeframe, since=since, limit=batch
        )
        if not raw:
            break
        part = pd.DataFrame(
            raw, columns=["timestamp", "open", "high", "low", "close", "volume"]
        )
        frames.append(part)
        remaining -= len(raw)
        since = int(raw[-1][0]) + 1
        if len(raw) < batch:
            break

    if not frames:
        raise RuntimeError(f"No OHLCV for {symbol}")

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    return df.set_index("timestamp").astype(float)


def momentum_signal(closes: pd.Series, lookback: int) -> pd.Series:
    """Long if past lookback return > 0, else flat/short (sign of past return)."""
    past = closes.pct_change(lookback)
    return np.sign(past).replace(0.0, np.nan).ffill().fillna(0.0)


def reversal_signal(closes: pd.Series, lookback: int) -> pd.Series:
    """Fade the past lookback return (classic short-horizon reversal)."""
    past = closes.pct_change(lookback)
    return (-np.sign(past)).replace(0.0, np.nan).ffill().fillna(0.0)


def volume_filtered_signal(
    base_signal: pd.Series,
    volume: pd.Series,
    *,
    vol_window: int = 48,
    low_activity: bool = True,
) -> pd.Series:
    """
    Strengthen reversal on low activity, momentum on high activity.
    Filter keeps signal only when volume is below/above its rolling median.
    """
    med = volume.rolling(vol_window).median()
    mask = volume <= med if low_activity else volume >= med
    out = base_signal.where(mask, 0.0)
    return out.fillna(0.0)


def _hold_nonzero(raw: pd.Series, hold_bars: int) -> pd.Series:
    """Keep the most recent non-zero signal for `hold_bars` periods."""
    out = raw.fillna(0.0).astype(float)
    for lag in range(1, max(1, hold_bars)):
        out = out.mask(out == 0.0, raw.shift(lag).fillna(0.0))
    return out.fillna(0.0)


def jit_liquidity_signal(
    closes: pd.Series,
    volume: pd.Series,
    *,
    vol_window: int = 48,
    vol_mult: float = 3.0,
    ret_lookback: int = 1,
    move_quantile: float = 0.90,
    hold_bars: int = 3,
    use_dollar_volume: bool = False,
) -> pd.Series:
    """
    Just-in-time / forced-liquidity hypothesis (fire-sale style).

    When volume spikes *and* the price move is extreme, treat it as temporary
    liquidity provision / liquidation flow and **fade** the move for `hold_bars`.

    If `use_dollar_volume` is True, spike detection uses close * volume as a
    crude liquidation / forced-flow intensity proxy.

    Signal in {-1, 0, +1}.
    """
    # Activity measure: raw volume or dollar volume (liquidation / forced-flow proxy).
    activity = (volume * closes).astype(float) if use_dollar_volume else volume.astype(float)
    med = activity.rolling(vol_window, min_periods=max(5, vol_window // 4)).median()
    spike = activity > (vol_mult * med)

    ret = closes.pct_change(ret_lookback)
    thr = ret.abs().rolling(vol_window, min_periods=max(5, vol_window // 4)).quantile(
        move_quantile
    )
    extreme = ret.abs() >= thr
    event = (spike & extreme).fillna(False)

    raw = (-np.sign(ret)).where(event, 0.0).fillna(0.0)
    return _hold_nonzero(raw, hold_bars)


def high_vol_reversal_signal(
    closes: pd.Series,
    *,
    lookback: int = 1,
    vol_window: int = 48,
    vol_quantile: float = 0.7,
) -> pd.Series:
    """More reversal when realized volatility is elevated (macro dislocation proxy)."""
    ret = closes.pct_change()
    realized = ret.rolling(vol_window).std()
    high_vol = realized >= realized.rolling(
        vol_window * 2, min_periods=vol_window
    ).quantile(vol_quantile)
    base = reversal_signal(closes, lookback)
    return base.where(high_vol.fillna(False), 0.0).fillna(0.0)


def session_momentum_signal(
    closes: pd.Series,
    *,
    lookback: int = 6,
    session: str = "weekday",
) -> pd.Series:
    """
    Seasonality / institutional schedule hypothesis.
    Keep momentum only on weekdays or only on weekends (UTC).
    """
    base = momentum_signal(closes, lookback)
    weekday = closes.index.weekday
    if session == "weekday":
        mask = weekday < 5
    elif session == "weekend":
        mask = weekday >= 5
    else:
        raise ValueError("session must be 'weekday' or 'weekend'")
    return base.where(mask, 0.0).fillna(0.0)


def quiet_burst_momentum_signal(
    closes: pd.Series,
    volume: pd.Series,
    *,
    quiet_window: int = 24,
    burst_mult: float = 2.0,
    mom_lookback: int = 3,
    hold_bars: int = 4,
) -> pd.Series:
    """
    After a quiet volume regime, a burst of activity + directional move
    continues briefly (liquidity arrives 'just in time' to facilitate trend).
    Opposite cousin of the fade-style JIT hypothesis.
    """
    med = volume.rolling(quiet_window).median()
    quiet = volume.rolling(quiet_window).mean() <= med
    burst = volume > (burst_mult * med)
    trigger = quiet.shift(1).fillna(False) & burst
    mom = momentum_signal(closes, mom_lookback)
    raw = mom.where(trigger, 0.0).fillna(0.0)
    return _hold_nonzero(raw, hold_bars)


def hypothesis_tournament(
    closes: pd.Series,
    volume: pd.Series,
    *,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
) -> pd.DataFrame:
    """Run a fixed menu of research hypotheses and rank by Sharpe."""
    candidates: dict[str, pd.Series] = {
        "H1_momentum_L48": momentum_signal(closes, 48),
        "H2_reversal_L1": reversal_signal(closes, 1),
        "H3_reversal_low_volume_L1": volume_filtered_signal(
            reversal_signal(closes, 1), volume, low_activity=True
        ),
        "H3_momentum_high_volume_L24": volume_filtered_signal(
            momentum_signal(closes, 24), volume, low_activity=False
        ),
        "H4_jit_liquidity_fade": jit_liquidity_signal(closes, volume),
        "H5_weekday_momentum_L6": session_momentum_signal(
            closes, lookback=6, session="weekday"
        ),
        "H5_weekend_momentum_L6": session_momentum_signal(
            closes, lookback=6, session="weekend"
        ),
        "H6_high_vol_reversal_L1": high_vol_reversal_signal(closes, lookback=1),
        "H7_quiet_burst_momentum": quiet_burst_momentum_signal(closes, volume),
    }

    rows = []
    for name, signal in candidates.items():
        _, rep = unconstrained_backtest(
            closes,
            signal,
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
        )
        row = report_to_series(name, rep).to_dict()
        row["hypothesis"] = name
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .set_index("hypothesis")
        .sort_values("sharpe", ascending=False)
    )


def jit_parameter_grid(
    closes: pd.Series,
    volume: pd.Series,
    *,
    vol_mults: list[float] | None = None,
    hold_bars_list: list[int] | None = None,
    move_quantiles: list[float] | None = None,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
) -> pd.DataFrame:
    """Sensitivity of H4 JIT fade to spike threshold / hold / extremity."""
    vol_mults = vol_mults or [2.0, 2.5, 3.0, 4.0, 5.0]
    hold_bars_list = hold_bars_list or [1, 2, 3, 6]
    move_quantiles = move_quantiles or [0.80, 0.90, 0.95]
    rows = []
    for vol_mult in vol_mults:
        for hold_bars in hold_bars_list:
            for q in move_quantiles:
                signal = jit_liquidity_signal(
                    closes,
                    volume,
                    vol_mult=vol_mult,
                    hold_bars=hold_bars,
                    move_quantile=q,
                )
                _, rep = unconstrained_backtest(
                    closes,
                    signal,
                    cost_bps=cost_bps,
                    periods_per_year=periods_per_year,
                )
                row = report_to_series(
                    f"jit_m{vol_mult}_h{hold_bars}_q{q}", rep
                ).to_dict()
                row.update(
                    {
                        "vol_mult": vol_mult,
                        "hold_bars": hold_bars,
                        "move_quantile": q,
                        "active_frac": float((signal != 0).mean()),
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False)


def quiet_burst_parameter_grid(
    closes: pd.Series,
    volume: pd.Series,
    *,
    burst_mults: list[float] | None = None,
    hold_bars_list: list[int] | None = None,
    mom_lookbacks: list[int] | None = None,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
) -> pd.DataFrame:
    burst_mults = burst_mults or [1.5, 2.0, 3.0]
    hold_bars_list = hold_bars_list or [2, 4, 8]
    mom_lookbacks = mom_lookbacks or [1, 3, 6]
    rows = []
    for burst_mult in burst_mults:
        for hold_bars in hold_bars_list:
            for mom_lookback in mom_lookbacks:
                signal = quiet_burst_momentum_signal(
                    closes,
                    volume,
                    burst_mult=burst_mult,
                    hold_bars=hold_bars,
                    mom_lookback=mom_lookback,
                )
                _, rep = unconstrained_backtest(
                    closes,
                    signal,
                    cost_bps=cost_bps,
                    periods_per_year=periods_per_year,
                )
                row = report_to_series(
                    f"burst_m{burst_mult}_h{hold_bars}_L{mom_lookback}", rep
                ).to_dict()
                row.update(
                    {
                        "burst_mult": burst_mult,
                        "hold_bars": hold_bars,
                        "mom_lookback": mom_lookback,
                        "active_frac": float((signal != 0).mean()),
                    }
                )
                rows.append(row)
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False)


def multi_asset_tournament(
    exchange,
    symbols: list[str],
    *,
    timeframe: str = "1h",
    max_bars: int = 1500,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
) -> pd.DataFrame:
    """Run the fixed hypothesis menu on several symbols and stack results."""
    frames = []
    for symbol in symbols:
        ohlcv = fetch_ohlcv_paginated(
            exchange, symbol, timeframe, max_bars=max_bars
        )
        table = hypothesis_tournament(
            ohlcv["close"],
            ohlcv["volume"],
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
        ).reset_index()
        table.insert(0, "symbol", symbol)
        frames.append(table)
    return pd.concat(frames, ignore_index=True).sort_values(
        ["symbol", "sharpe"], ascending=[True, False]
    )


def combine_signals(
    signals: dict[str, pd.Series],
    weights: dict[str, float] | None = None,
) -> pd.Series:
    """
    Simple research weighting: weighted average of signed signals, then sign().
    Equal-weight if weights omitted.
    """
    names = list(signals)
    if not names:
        raise ValueError("No signals to combine")
    weights = weights or {name: 1.0 for name in names}
    total_w = sum(abs(weights.get(name, 0.0)) for name in names)
    if total_w <= 0:
        raise ValueError("Weights must sum to a positive value")
    blended = sum(
        signals[name].fillna(0.0) * (weights.get(name, 0.0) / total_w) for name in names
    )
    return np.sign(blended).replace(0.0, np.nan).ffill().fillna(0.0)


def build_component_signals(
    closes: pd.Series,
    volume: pd.Series,
    *,
    mom_lookback: int = 48,
    rev_lookback: int = 1,
) -> dict[str, pd.Series]:
    """Canonical building blocks for the course-style ensemble."""
    return {
        "momentum": momentum_signal(closes, mom_lookback),
        "reversal": reversal_signal(closes, rev_lookback),
        "quiet_burst": quiet_burst_momentum_signal(
            closes, volume, burst_mult=3.0, hold_bars=4, mom_lookback=3
        ),
        "jit_fade": jit_liquidity_signal(closes, volume),
    }


def strategy_performance_table(
    closes: pd.Series,
    signals: dict[str, pd.Series],
    *,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Backtest each named signal; return metrics table + equity frames."""
    rows = []
    frames: dict[str, pd.DataFrame] = {}
    for name, signal in signals.items():
        bt, rep = unconstrained_backtest(
            closes,
            signal,
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
        )
        rows.append(report_to_series(name, rep))
        frames[name] = bt
    table = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    return table, frames


def ensemble_weight_search(
    closes: pd.Series,
    components: dict[str, pd.Series],
    *,
    weight_grid: list[float] | None = None,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
    include: tuple[str, ...] = ("momentum", "quiet_burst", "reversal"),
) -> pd.DataFrame:
    """
    Search simplex weights for selected components (default 3-way).
    For 2 components uses a 1D grid; for 3 uses a coarse triangle grid.
    """
    names = [n for n in include if n in components]
    if len(names) < 2:
        raise ValueError("Need at least two components for an ensemble")
    weight_grid = weight_grid or [0.0, 0.25, 0.5, 0.75, 1.0]
    rows = []

    if len(names) == 2:
        a, b = names
        for wa in weight_grid:
            wb = 1.0 - wa
            weights = {a: wa, b: wb}
            signal = combine_signals(
                {a: components[a], b: components[b]}, weights=weights
            )
            _, rep = unconstrained_backtest(
                closes, signal, cost_bps=cost_bps, periods_per_year=periods_per_year
            )
            row = report_to_series(f"{a}:{wa:.2f}|{b}:{wb:.2f}", rep).to_dict()
            row.update({f"w_{a}": wa, f"w_{b}": wb, "label": f"{a}:{wa:.2f}|{b}:{wb:.2f}"})
            rows.append(row)
    else:
        # Use first three names; ignore extras for the coarse search.
        a, b, c = names[:3]
        for wa in weight_grid:
            for wb in weight_grid:
                if wa + wb > 1.0 + 1e-12:
                    continue
                wc = 1.0 - wa - wb
                weights = {a: wa, b: wb, c: wc}
                signal = combine_signals(
                    {a: components[a], b: components[b], c: components[c]},
                    weights=weights,
                )
                _, rep = unconstrained_backtest(
                    closes, signal, cost_bps=cost_bps, periods_per_year=periods_per_year
                )
                row = report_to_series(
                    f"{a}:{wa:.2f}|{b}:{wb:.2f}|{c}:{wc:.2f}", rep
                ).to_dict()
                row.update(
                    {
                        f"w_{a}": wa,
                        f"w_{b}": wb,
                        f"w_{c}": wc,
                        "label": f"{a}:{wa:.2f}|{b}:{wb:.2f}|{c}:{wc:.2f}",
                    }
                )
                rows.append(row)

    return pd.DataFrame(rows).sort_values("sharpe", ascending=False)


def sharpe_weighted_ensemble(
    closes: pd.Series,
    components: dict[str, pd.Series],
    *,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
    floor: float = 0.0,
) -> tuple[pd.Series, dict[str, float], pd.DataFrame]:
    """
    Weight components by max(Sharpe, floor), renormalize, then combine.
    Negative-Sharpe legs get floor weight (default 0 → dropped).
    """
    table, _ = strategy_performance_table(
        closes, components, cost_bps=cost_bps, periods_per_year=periods_per_year
    )
    weights: dict[str, float] = {}
    for name in components:
        sharpe = float(table.loc[name, "sharpe"]) if name in table.index else 0.0
        weights[name] = max(sharpe, floor)
    if sum(weights.values()) <= 0:
        weights = {name: 1.0 for name in components}
    signal = combine_signals(components, weights=weights)
    return signal, weights, table


def unconstrained_backtest(
    closes: pd.Series,
    signal: pd.Series,
    *,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
) -> tuple[pd.DataFrame, PerfReport]:
    """
    Unconstrained style backtest:
      position_t = signal_{t-1}
      gross_ret_t = position_t * asset_ret_t
      net_ret_t   = gross_ret_t - cost * |Δposition|
    """
    asset_ret = closes.pct_change().fillna(0.0)
    position = signal.shift(1).fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    cost = (cost_bps * BPS) * turnover
    gross = position * asset_ret
    net = gross - cost

    equity = (1.0 + net).cumprod()
    frame = pd.DataFrame(
        {
            "close": closes,
            "signal": signal,
            "position": position,
            "asset_ret": asset_ret,
            "gross_ret": gross,
            "net_ret": net,
            "turnover": turnover,
            "equity": equity,
        }
    )
    report = performance_metrics(
        net,
        asset_ret,
        turnover=turnover,
        periods_per_year=periods_per_year,
    )
    return frame, report


def performance_metrics(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    *,
    turnover: pd.Series | None = None,
    periods_per_year: float = 24 * 365,
) -> PerfReport:
    r = strategy_ret.dropna()
    b = benchmark_ret.reindex(r.index).fillna(0.0)
    if r.empty:
        return PerfReport(0, 0, 0, 0, 0, 0, 0, 0, 0)

    total = float((1.0 + r).prod() - 1.0)
    mu = float(r.mean())
    sigma = float(r.std(ddof=0))
    # CAGR from the realised path. Sharpe is the standard arithmetic
    # mean/std * sqrt(N) (rf = 0). The old version divided a compounded
    # (1+mu)^N - 1 by vol, which inflated positive Sharpes (BTC buy&hold
    # showed ~21) and capped negative ones near -1/vol.
    years = len(r) / periods_per_year
    ann_ret = (1.0 + total) ** (1.0 / years) - 1.0 if total > -1.0 and years > 0 else -1.0
    ann_vol = sigma * np.sqrt(periods_per_year)
    sharpe = mu / sigma * np.sqrt(periods_per_year) if sigma > 1e-12 else 0.0

    equity = (1.0 + r).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    max_dd = float(drawdown.min())

    # OLS beta / alpha vs buy-and-hold benchmark
    var_b = float(np.var(b.to_numpy()))
    if var_b < 1e-18:
        beta = 0.0
        alpha = float(r.mean())
    else:
        cov = float(np.cov(r.to_numpy(), b.to_numpy(), ddof=0)[0, 1])
        beta = cov / var_b
        alpha = float(r.mean() - beta * b.mean())
    ann_alpha = alpha * periods_per_year

    n_trades = int((turnover.fillna(0.0) > 0).sum()) if turnover is not None else 0
    avg_turnover = float(turnover.mean()) if turnover is not None else 0.0

    return PerfReport(
        total_return=total,
        ann_return=float(ann_ret),
        ann_vol=float(ann_vol),
        sharpe=float(sharpe),
        max_drawdown=max_dd,
        alpha=float(ann_alpha),
        beta=float(beta),
        n_trades=n_trades,
        turnover=avg_turnover,
    )


def report_to_series(name: str, report: PerfReport) -> pd.Series:
    return pd.Series(
        {
            "total_return": report.total_return,
            "ann_return": report.ann_return,
            "ann_vol": report.ann_vol,
            "sharpe": report.sharpe,
            "max_drawdown": report.max_drawdown,
            "alpha": report.alpha,
            "beta": report.beta,
            "n_trades": report.n_trades,
            "avg_turnover": report.turnover,
        },
        name=name,
    )


def horizon_scan(
    closes: pd.Series,
    volume: pd.Series | None,
    *,
    lookbacks: list[int],
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
    use_volume_filter: bool = False,
) -> pd.DataFrame:
    rows = []
    for lb in lookbacks:
        for kind, builder in (
            ("momentum", momentum_signal),
            ("reversal", reversal_signal),
        ):
            signal = builder(closes, lb)
            label = f"{kind}_L{lb}"
            if use_volume_filter and volume is not None:
                low_activity = kind == "reversal"
                signal = volume_filtered_signal(
                    signal, volume, low_activity=low_activity
                )
                label += "_volfilt"
            _, rep = unconstrained_backtest(
                closes,
                signal,
                cost_bps=cost_bps,
                periods_per_year=periods_per_year,
            )
            row = report_to_series(label, rep).to_dict()
            row["strategy"] = label
            row["kind"] = kind
            row["lookback"] = lb
            rows.append(row)
    return pd.DataFrame(rows).set_index("strategy").sort_values("sharpe", ascending=False)


def train_test_holdout(
    closes: pd.Series,
    signal: pd.Series,
    *,
    train_frac: float = 0.7,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
) -> dict:
    """Evaluate a fixed signal on in-sample vs out-of-sample holdout."""
    if not 0.1 < train_frac < 0.95:
        raise ValueError("train_frac should be between 0.1 and 0.95")
    split = int(len(closes) * train_frac)
    if split < 50 or len(closes) - split < 20:
        raise ValueError("Not enough bars for holdout split")

    is_bt, is_rep = unconstrained_backtest(
        closes.iloc[:split],
        signal.iloc[:split],
        cost_bps=cost_bps,
        periods_per_year=periods_per_year,
    )
    oos_bt, oos_rep = unconstrained_backtest(
        closes.iloc[split:],
        signal.iloc[split:],
        cost_bps=cost_bps,
        periods_per_year=periods_per_year,
    )
    return {
        "split_index": split,
        "is_report": is_rep,
        "oos_report": oos_rep,
        "is_bt": is_bt,
        "oos_bt": oos_bt,
    }


def _best_momentum_lookback(
    closes: pd.Series,
    *,
    lookbacks: list[int],
    cost_bps: float,
    periods_per_year: float,
) -> tuple[int, PerfReport]:
    best_lb: int | None = None
    best_rep: PerfReport | None = None
    for lb in lookbacks:
        if len(closes) <= lb + 5:
            continue
        _, rep = unconstrained_backtest(
            closes,
            momentum_signal(closes, lb),
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
        )
        if best_rep is None or rep.sharpe > best_rep.sharpe:
            best_lb, best_rep = lb, rep
    if best_lb is None or best_rep is None:
        raise ValueError("No valid momentum lookback on this window")
    return best_lb, best_rep


def walk_forward_momentum(
    closes: pd.Series,
    *,
    lookbacks: list[int] | None = None,
    train_bars: int = 500,
    test_bars: int = 168,
    step_bars: int | None = None,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Walk-forward for momentum lookback selection.

    Each fold: choose best lookback on train, trade only the next test window.
    """
    lookbacks = lookbacks or [6, 12, 24, 48, 72, 168]
    step = step_bars or test_bars
    rows: list[dict] = []
    oos_rets: list[pd.Series] = []
    start = 0

    while True:
        train_end = start + train_bars
        test_end = train_end + test_bars
        if test_end > len(closes):
            break
        train_closes = closes.iloc[start:train_end]
        test_closes = closes.iloc[train_end:test_end]
        best_lb, train_rep = _best_momentum_lookback(
            train_closes,
            lookbacks=lookbacks,
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
        )
        window = closes.iloc[start:test_end]
        full_signal = momentum_signal(window, best_lb)
        test_signal = full_signal.iloc[-len(test_closes) :]
        test_bt, test_rep = unconstrained_backtest(
            test_closes,
            test_signal,
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
        )
        rows.append(
            {
                "fold_start": str(train_closes.index[0]),
                "train_end": str(train_closes.index[-1]),
                "test_end": str(test_closes.index[-1]),
                "best_lookback": best_lb,
                "train_sharpe": train_rep.sharpe,
                "oos_sharpe": test_rep.sharpe,
                "oos_total_return": test_rep.total_return,
                "oos_max_drawdown": test_rep.max_drawdown,
                "oos_n_trades": test_rep.n_trades,
            }
        )
        oos_rets.append(test_bt["net_ret"])
        start += step

    if not rows:
        raise ValueError("Not enough data for walk-forward folds")

    folds = pd.DataFrame(rows)
    stitched = pd.concat(oos_rets).sort_index()
    stitched = stitched[~stitched.index.duplicated(keep="first")]
    equity = (1.0 + stitched.fillna(0.0)).cumprod()
    equity.name = "oos_equity"
    return folds, equity


def walk_forward_ensemble(
    closes: pd.Series,
    volume: pd.Series,
    *,
    train_bars: int = 500,
    test_bars: int = 168,
    step_bars: int | None = None,
    cost_bps: float = DEFAULT_MARKET_COST_BPS,
    periods_per_year: float = 24 * 365,
    weight_grid: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Walk-forward for ensemble weights (momentum / quiet_burst / reversal)."""
    step = step_bars or test_bars
    weight_grid = weight_grid or [0.0, 0.25, 0.5, 0.75, 1.0]
    rows: list[dict] = []
    oos_rets: list[pd.Series] = []
    start = 0

    while True:
        train_end = start + train_bars
        test_end = train_end + test_bars
        if test_end > len(closes):
            break

        train_components = build_component_signals(
            closes.iloc[start:train_end], volume.iloc[start:train_end]
        )
        search = ensemble_weight_search(
            closes.iloc[start:train_end],
            train_components,
            include=("momentum", "quiet_burst", "reversal"),
            weight_grid=weight_grid,
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
        )
        best = search.iloc[0]
        weights = {
            "momentum": float(best["w_momentum"]),
            "quiet_burst": float(best["w_quiet_burst"]),
            "reversal": float(best["w_reversal"]),
        }

        window_components = build_component_signals(
            closes.iloc[start:test_end], volume.iloc[start:test_end]
        )
        full_signal = combine_signals(
            {
                "momentum": window_components["momentum"],
                "quiet_burst": window_components["quiet_burst"],
                "reversal": window_components["reversal"],
            },
            weights=weights,
        )
        test_closes = closes.iloc[train_end:test_end]
        test_signal = full_signal.iloc[-len(test_closes) :]
        test_bt, test_rep = unconstrained_backtest(
            test_closes,
            test_signal,
            cost_bps=cost_bps,
            periods_per_year=periods_per_year,
        )
        rows.append(
            {
                "fold_start": str(closes.index[start]),
                "train_end": str(closes.index[train_end - 1]),
                "test_end": str(closes.index[test_end - 1]),
                "w_momentum": weights["momentum"],
                "w_quiet_burst": weights["quiet_burst"],
                "w_reversal": weights["reversal"],
                "train_sharpe": float(best["sharpe"]),
                "oos_sharpe": test_rep.sharpe,
                "oos_total_return": test_rep.total_return,
                "oos_max_drawdown": test_rep.max_drawdown,
                "oos_n_trades": test_rep.n_trades,
            }
        )
        oos_rets.append(test_bt["net_ret"])
        start += step

    if not rows:
        raise ValueError("Not enough data for ensemble walk-forward")

    folds = pd.DataFrame(rows)
    stitched = pd.concat(oos_rets).sort_index()
    stitched = stitched[~stitched.index.duplicated(keep="first")]
    equity = (1.0 + stitched.fillna(0.0)).cumprod()
    equity.name = "oos_equity"
    return folds, equity


def summarize_oos_equity(
    equity: pd.Series,
    *,
    periods_per_year: float = 24 * 365,
) -> PerfReport:
    """Convert a stitched OOS equity curve into a PerfReport."""
    rets = equity.pct_change().fillna(0.0)
    zeros = pd.Series(0.0, index=rets.index)
    return performance_metrics(rets, zeros, periods_per_year=periods_per_year)
