# my-fund — quant pipeline (crypto-first, IBKR later)

Same architecture on both venues:

```
STRATEGY → RISK → EXECUTION → venue
```

**Crypto (recommended start):** `Python → CCXT/public data → paper engine`  
**Equities later:** `Python → TWS → IBKR paper`

Strategy never imports a broker. Only the execution layer does.

## Research plan, journal and Research Lab

Target: net out-of-sample Sharpe ≥ 0.5 that passes every hard gate. Plan,
metrics, gates and protocol: [docs/STRATEGY_PLAN.md](docs/STRATEGY_PLAN.md).

```bash
python scripts/research_00_update_panel.py   # bring daily spot panel up to yesterday (incremental)
python scripts/research_01_baselines.py      # seed journal with pre-registered baselines
python scripts/research_02_twsq_confirm.py   # cross-check trend book in the TWSQ backtester
python scripts/research_03_fetch_perps.py    # Binance perp closes + funding → data/carry/
python scripts/research_04_walkforward.py trend|carry|combo   # walk-forward, logged
python scripts/research_05_robustness.py     # lookahead, cost sweep, PBO, placebo
python scripts/research_06_holdout.py dev|holdout   # freeze candidates, then one holdout pass
python scripts/research_07_rebalancing.py dev|holdout  # rebalancing premium
python scripts/research_08_carry_v2.py dev|holdout     # funding carry, maker costs
python scripts/research_09_bear_ideas.py dev|holdout   # trend L/S, funding L/S on perps
python scripts/research_10_equities.py dev|holdout     # ETF strategies (Yahoo data, excess of T-bills)
python scripts/research_11_portfolio.py dev            # ensemble + beta hedge + leverage
python scripts/paper_01_forward.py                     # daily forward paper: crypto trend + gated carry
python scripts/paper_02_equities.py                    # daily forward paper: equities E2
python scripts/paper_03_positioning.py                  # daily forward paper: crypto L (fade retail positioning)
streamlit run app.py                         # sidebar → Research Lab
```

Every run is logged to `data/research_journal.db` (equity CSVs in
`data/journal/<id>/`) and graded by `trading/research/metrics.py`.

## Strategy descriptions

Full English catalog (rules, parameters, intuition):  
[docs/STRATEGIES.md](docs/STRATEGIES.md)

TWSQ-compatible Alpha subclasses (SMA trend, z-score reversion, Donchian
breakout): [docs/TWSQ_ALPHAS.md](docs/TWSQ_ALPHAS.md)

Class-project research summary:  
[docs/RESEARCH_FINDINGS.md](docs/RESEARCH_FINDINGS.md)

Project roadmap / checklist: [TODO.md](TODO.md)

| ID | One-liner |
|----|-----------|
| `moving_average` | Long when price > MA(window) |
| `momentum` | Long when lookback return > 0 (H1) |
| `reversal` | Long after a down lookback move (H2) |
| `jit_liquidity` | Fade volume-spike + extreme moves (H4 JIT) |
| `quiet_burst` | Ride post-quiet volume bursts (H7) |
| `ensemble` | Weighted blend of momentum / quiet_burst / reversal |

---

## Research notebook (Class Project)

Statistical arbitrage research (momentum / reversal, unconstrained backtest, 20 bps costs):

```bash
source .venv/bin/activate
pip install -e .
jupyter notebook notebooks/stat_arb_crypto_research.ipynb
```

Helpers live in `trading/research/`. After you find a signal that survives costs, register it in `trading/strategies.py` and paper-trade via the dashboard.

Named hypotheses in the notebook / `hypothesis_tournament()`:

- H1 momentum · H2 reversal · H3 volume conditioning
- **H4 just-in-time liquidity fade** (volume spike + extreme move → fade)
- H5 weekday/weekend · H6 high-vol reversal · H7 quiet→burst momentum

Paper strategy `jit_liquidity` is available in the dashboard and via:

```bash
STRATEGY_ID=jit_liquidity python scripts/crypto_04_strategy_cycle.py
STRATEGY_ID=quiet_burst python scripts/crypto_04_strategy_cycle.py

# Multi-asset tournament + JIT/H7 grids → data/research_*.csv + PNG plots
python scripts/crypto_05_hypothesis_tournament.py
# plots land in data/research_plots/
#   sharpe_heatmap.png
#   btc_top_hypotheses.png
#   jit_grid_heatmap.png
#   burst_grid_heatmap.png
#   equity_comparison.png

# Strategy performance + weighted ensemble search
python scripts/crypto_06_ensemble_performance.py
# Walk-forward / OOS validation
python scripts/crypto_07_walkforward.py
# Hourly-style paper scheduler (momentum + ensemble profiles)
python scripts/crypto_08_paper_scheduler.py
# Class metrics HTML report
python scripts/crypto_09_class_report.py
#   → data/reports/stat_arb_crypto_report.html

# JIT on short TFs + dollar-volume (liquidation proxy)
python scripts/crypto_10_jit_short_tf.py

# Optional: hourly paper scheduler via launchd
# cp scripts/com.myfund.paper-scheduler.plist ~/Library/LaunchAgents/
# launchctl load ~/Library/LaunchAgents/com.myfund.paper-scheduler.plist
#   strategy_performance.png
#   ensemble_equity.png
#   ensemble_weight_heatmap.png
# Paper: STRATEGY_ID=ensemble python scripts/crypto_04_strategy_cycle.py
```

## Crypto path (start here)

## Dashboard

The local dashboard is paper-only. It stores its controls, audit trail and
equity snapshots in `data/trading.db`; API keys are never exposed in the UI.

```bash
source .venv/bin/activate
pip install -e .
streamlit run app.py
```

Dashboard controls:

- **Global kill switch** is persisted in SQLite and checked before each cycle.
- **Observe mode** blocks all new orders while retaining market-data access.
- **Paper only** is enforced on the server; the UI cannot enable live trading.
- Configure named strategy profiles, compare backtests, and inspect portfolio
  equity/drawdown and the append-only audit log.
- Profiles are saved without credentials under `data/profiles/`; the local control
  plane and runs live in `data/trading.db`.
- Risk limits include position/order quantity, order/position notional, daily loss,
  drawdown, and daily order count. Type `FLATTEN` in the dashboard to explicitly
  close a selected **paper** position.

IBKR paper is wired through the same broker adapter as crypto paper. Start TWS
paper (port **7497**) or IB Gateway paper (**4002**), then select **IBKR Paper**
in the dashboard and run a cycle. Live ports 7496/4001 are refused.

### Why

- No TWS / local terminal
- Public market data without API keys
- Your own paper engine: cash, positions, fees, slippage, P&L
- Swap paper → live by flipping `CRYPTO_MODE` + trade-only keys

### Layout

```
trading/
  strategy.py          # pure alpha
  risk.py              # sizing / kill switch
  crypto/
    market.py          # CCXT public OHLCV / ticker
    paper.py           # virtual exchange
    execution.py       # PaperExecution | CcxtLiveExecution
    backtest.py
    bot.py             # one cycle
scripts/
  crypto_01_fetch_data.py
  crypto_02_backtest.py
  crypto_03_paper_cycle.py
```

### Setup

```bash
cd /Users/vitaliiaioffe/PycharmProjects/my-fund
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # if needed
```

### Run

```bash
# 1) live public BTC/USDT candles (no keys)
python scripts/crypto_01_fetch_data.py

# 2) backtest MA20 on recent history
python scripts/crypto_02_backtest.py

# 3) one paper cycle: signal → risk → virtual fill (state in data/)
python scripts/crypto_03_paper_cycle.py

# 4) paper cycle with research strategy (momentum lookback=48 by default)
STRATEGY_ID=momentum LOOKBACK=48 python scripts/crypto_04_strategy_cycle.py
STRATEGY_ID=reversal LOOKBACK=1 python scripts/crypto_04_strategy_cycle.py
```

Default paper costs follow the class brief: **7 bps fee + 13 bps slippage = 20 bps** all-in.

Default paper book: `$10,000` USDT, `$1,000` notional when long, fee `10 bps`, slippage `5 bps`.

### API keys (only for live)

Create keys on the exchange with:

- Read account / market data
- Trade

Never: Withdraw / Transfer.

Then set in `.env`:

```
CRYPTO_MODE=live
EXCHANGE_API_KEY=...
EXCHANGE_API_SECRET=...
```

Stay on `CRYPTO_MODE=paper` until paper matches expectations for weeks.

### Loop later (24/7)

Cron / launchd / VPS every 5–60 minutes:

```bash
python scripts/crypto_03_paper_cycle.py
```

---

## IBKR path (equities paper)

Needs TWS Paper on port `7497`. See previous setup in `scripts/01_*` … `03_*` and `python -m trading.main`.

| Mode | Port |
|------|------|
| TWS Paper | 7497 |
| TWS Live | 7496 |

No API key for TWS — local TCP to TWS/Gateway.

---

## Suggested roadmap

1. Fetch BTC/ETH data  
2. Define strategy (now: price vs MA20)  
3. Backtest  
4. Paper engine + live prices  
5. Paper bot for days/weeks  
6. Trade-only API keys, tiny live size ($100–500)  
7. Compare live fills vs backtest  
8. Port same strategy/risk to IBKR equities  

Official refs: [CCXT](https://github.com/ccxt/ccxt) · [Binance API](https://binance-docs.github.io/apidocs/) · [Kraken API](https://docs.kraken.com/api/) · [IBKR TWS API](https://www.interactivebrokers.com/campus/ibkr-api-page/twsapi-doc/)
