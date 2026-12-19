# TWSQ alpha strategies

`trading/twsq_alphas.py` provides three TWSQ `Alpha` subclasses. They use the
framework's bar, position, target-order, and routing methods, so one class can
run in its backtester and live runner.

| Class | Signal | Default parameters |
| --- | --- | --- |
| `SmaTrendAlpha` | Fast SMA above/below slow SMA | `fast_window=20`, `slow_window=80` |
| `ZScoreMeanReversionAlpha` | Fade deviations from a rolling mean, exit when normalized | `lookback=48`, `entry_z=2.0`, `exit_z=0.5` |
| `DonchianBreakoutAlpha` | Enter a new N-bar high/low, retain target until the next breakout | `lookback=55` |
| `VolatilityRegimeTrendAlpha` | SMA trend only when recent realized volatility exceeds a floor | `minimum_volatility=0.005` |

## Setup

TWSQ is intentionally not vendored into this repository: the copy supplied
with this task says it must not be redistributed. Install your authorized copy
into the same virtual environment:

```bash
source .venv/bin/activate
pip install -e /path/to/twsq
```

## Backtest examples

Run these from the repository root. Use `allow_short=True` only for backtest
research unless the live broker has explicitly been verified to support shorts.

```python
from trading.twsq_alphas import DonchianBreakoutAlpha, SmaTrendAlpha, ZScoreMeanReversionAlpha

trend = SmaTrendAlpha.run_backtest(
    start_ts="2024-01-01", end_ts="2024-06-01", freq="1h",
    symbol="BTC/USD", notional=1_000, fast_window=20, slow_window=80,
)

reversion = ZScoreMeanReversionAlpha.run_backtest(
    start_ts="2024-01-01", end_ts="2024-06-01", freq="1h",
    symbol="ETH/USD", notional=1_000, lookback=48, entry_z=2.0, exit_z=0.5,
    allow_short=True,
)

breakout = DonchianBreakoutAlpha.run_backtest(
    start_ts="2024-01-01", end_ts="2024-06-01", freq="4h",
    symbol="BTC/USD", notional=1_000, lookback=55,
)

print(trend.pos_pnl.tail())
print(trend.orders.tail())
```

## One-command comparison and tracking

Use the included runner to backtest all three strategies against the same
market period and assumptions. It uses the identical alpha signal logic with
the project's paper portfolio (starting cash, fees, and slippage), so results
are bounded and interpretable. TWSQ's legacy downloader is not used here
because it fetches an exchange's full history for every new local cache.

```bash
source .venv/bin/activate
python scripts/twsq_01_backtest_alphas.py --start 2026-08-01 --end 2026-09-20
```

The comparison uses a signal from completed candles and executes on the next
candle's open, includes 7 bps fees plus 13 bps slippage by default, and skips
small target adjustments below a $100 `--deadband`. It also plots a same-
notional buy-and-hold sleeve and reports `excess_return_pct` and
`annualized_sharpe`; pass another deadband only after defining it before the
test, for example `--deadband 50`.

After it finishes, inspect these files:

```
data/twsq/
  strategy_summary.csv              # one row per strategy per run: return, drawdown, fees, fills
  runs/<timestamp>/summary.csv       # just the latest comparison
  runs/<timestamp>/equity.png        # three strategy equity lines on one chart
  runs/<timestamp>/<strategy>_equity.csv  # every equity timestamp
  runs/<timestamp>/<strategy>_fills.csv   # each simulated order and fill
```

Compare strategies over the same dates, symbol, frequency, notional, fees, and
slippage. A higher return alone is not sufficient: prefer a tolerable
`max_drawdown_pct`, enough (but not excessive)
`filled_orders`, and fees that do not consume the gross edge.

Treat a strategy as a **paper-trading candidate**, not a live candidate, only
when it has positive excess return versus its same-notional buy-and-hold
benchmark on multiple assets and independent time windows, an annualized
Sharpe above 1 after costs, and a drawdown that fits the risk budget. Do not
choose parameters solely because they won one historical window.

## Volatility-regime hypothesis

Run the separated selection/validation test with:

```bash
python scripts/twsq_02_volatility_regime_research.py
```

It chooses one of five pre-defined realized-volatility floors on the first 60%
of recent BTC data, then grades that one chosen configuration on the later BTC
period and ETH. Its CSV artifacts are stored under
`data/twsq/volatility_regime/`. This process rejects a rule if either unseen
test fails the benchmark, Sharpe, or drawdown gates.

`notional` is converted to the base-asset quantity at every rebalance. All
classes are long-only by default: a bearish signal moves the target to zero.
TWSQ's backtester can research short targets with `allow_short=True`; its
documentation says live shorting support is not guaranteed.

## Live use

After completing a realistic, cost-inclusive backtest and paper validation,
the same class can be started by TWSQ:

```python
SmaTrendAlpha.run_live(
    freq="1h", symbol="BTC/USD", notional=100, fast_window=20, slow_window=80,
)
```

TWSQ's default live path is Kraken. Confirm its account configuration, order
minimums, and asset symbols before using `run_live`; this repository does not
enable or manage live trading for these strategies.
