# my-fund TODO

## Done

- [x] IBKR paper scaffolding (TWS connect / market data / order scripts)
- [x] Crypto paper engine (CCXT public data, fees/slippage, portfolio JSON)
- [x] Risk / control plane (kill switch, observe, paper-only, SQLite audit)
- [x] Streamlit dashboard (overview, strategies, brokers, risk, runs)
- [x] Strategy registry: `moving_average`, `momentum`, `reversal`, `jit_liquidity`, `quiet_burst`, `ensemble`
- [x] Research notebook + hypothesis tournament (incl. JIT liquidity)
- [x] Multi-asset scans + research PNG plots
- [x] Ensemble weight search + performance comparison
- [x] English strategy catalog — `docs/STRATEGIES.md`

## Sharpe ≥ 0.5 track (see docs/STRATEGY_PLAN.md)

- [x] Fix Sharpe formula in `performance_metrics` (was compounded return / vol)
- [x] Scorecard + gates, research journal, Research Lab UI, TWSQ cross-check
- [ ] Re-run notebook + class report with the corrected Sharpe
- [x] Decided: no history extension (2026-12-06); judge on 2021+ walk-forward + holdout
- [x] Robustness: lookahead truncation, cost sweep, PBO, placebo → `scripts/research_05_robustness.py`
- [ ] Optional: add delisted coins 2021+ (survivorship bias, long books look better than they were)
- [x] P1 trend: 12-config walk-forward → OOS Sharpe 1.15, DSR 0.898 (just short), bull window only
- [x] P2 funding carry walk-forward → fails (dormant since 2025, costs eat half); blend 50/50 → 1.22, DSR 0.43
- [ ] Trend: beats random timing (p<0.01) but not 19%-sized BTC in 2023–25; BTC-regime filter as separate idea
- [ ] Carry v2 only with cheaper execution (maker fees), as a new idea + grid
- [ ] TWSQ cross-check of the walk-forward-chosen trend configs
- [x] Holdout run once (2025-11 → 2026-12-05): trend A −12% / Sharpe −0.89, B −30%, C −15% → all rejected (BTC −61%)
- [x] Rebalancing premium #8: dev −31.7% / Sharpe −0.58, negative before costs → rejected, holdout not used
- [x] Carry v2 (maker): dev Sharpe 5.69 pass → holdout +0.9%, fails 2x cost + DSR (funding negative in the bear) → rejected
- [x] Bear-market ideas: D trend L/S (dev 0.29, not run on holdout), F funding L/S (dev 0.63 → holdout −31.9%) → both rejected
- [x] Stablecoin bug: RLUSD/U/BFUSD entered the universe in 2026; excluded in universe_and_costs (dev unaffected, verdicts unchanged)
- [x] Forward paper: crypto trend + gated carry (`paper_01_forward.py`), equities E2 (`paper_02_equities.py`)
- [ ] Load the two launchd agents (needs your OK): `scripts/com.myfund.paper-*.plist`
- [x] Equities: E1 0.42, E3 0.41 rejected; **E2 sector momentum passes dev + blind holdout Sharpe 0.60** → paper
- [x] Ensemble / beta hedge / leverage: hedging removes the return (hedged Sharpe ~0) → rejected
- [x] Crypto G (BTC/ETH trend L/S) 0.32, H (short-term reversal) −1.20, I (BTC time-of-day) −3.60 → all rejected on dev
- [x] Crypto J (short-term momentum) −0.17, K (taker flow) 0.26 rejected; M (on-chain) dev 0.88 → holdout −8% rejected
- [x] **Crypto L (fade retail long/short ratio, BTC perp): dev 0.58 → holdout +44.9% / Sharpe 1.98** → paper (`paper_03_positioning.py`)
- [x] L diagnostics: not bear beta (timing +43% of +47%), overlaps short-term trend, DSR 0.43 (N=8); kill rule pre-declared
- [ ] Load `com.myfund.paper-positioning.plist` with the other two
- [ ] After 4–8 weeks of paper: compare paper vs backtest tracking; then IBKR paper orders for E2 (TWS port 7497)

## Next (priority)

### Research / class project
- [x] Walk-forward / out-of-sample validation for `momentum` and `ensemble`
  - script: `python scripts/crypto_07_walkforward.py`
- [x] Export a class-ready metrics report (returns, vol, Sharpe, max DD, alpha/beta)
  - `python scripts/crypto_09_class_report.py` → `data/reports/stat_arb_crypto_report.html`
- [x] Re-test `jit_liquidity` on shorter timeframes (5m/15m) and/or liquidation-aware features
  - `python scripts/crypto_10_jit_short_tf.py` (volume vs dollar-volume proxy)
- [x] Document research conclusions in the notebook section 9 (fill blanks)
  - also `docs/RESEARCH_FINDINGS.md`

### Paper trading ops
- [x] Scheduler for continuous paper cycles (launchd/cron) on `momentum` + `ensemble`
  - run once: `python scripts/crypto_08_paper_scheduler.py`
  - launchd template: `scripts/com.myfund.paper-scheduler.plist`
- [x] Separate paper profiles per strategy (`data/profiles/`)
- [x] Alerting when kill switch arms or daily loss limit hits
  - `trading/alerts.py` → `data/alerts.log` (+ optional `ALERT_WEBHOOK_URL`)

### Platform
- [x] Unify IBKR paper into the same broker adapter used by the dashboard (execution, not diagnostics-only)
  - `trading/ibkr/bot.py` + dashboard Run button; live ports refused
- [x] Generic backtest UI already exists — add side-by-side strategy comparison save/load
  - saved under `data/comparisons/*.json` from Strategies tab
- [ ] Optional: WebSocket live marks for crypto (still paper fills)

### Live (last)
- [ ] Trade-only exchange API keys (no withdraw)
- [ ] Tiny live size ($100–500) only after paper matches expectations
- [ ] Compare live fills vs backtest (slippage, misses, errors)

## Suggested order

1. Walk-forward on BTC momentum / ensemble  
2. Paper scheduler + 2 strategy profiles  
3. Class metrics report export  
4. IBKR dashboard adapter  
5. Live only after (1)–(2) look sane  

## Quick commands

```bash
# research + plots
python scripts/crypto_05_hypothesis_tournament.py
python scripts/crypto_06_ensemble_performance.py

# paper
STRATEGY_ID=momentum LOOKBACK=48 python scripts/crypto_04_strategy_cycle.py
STRATEGY_ID=ensemble python scripts/crypto_04_strategy_cycle.py

# UI
streamlit run app.py
```
