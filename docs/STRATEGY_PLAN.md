# Strategy plan: reaching a net Sharpe of 0.5

Status: 2026-12-05. Live numbers are in the Research Lab (`streamlit run app.py`
→ **Research Lab** in the sidebar). This document covers how we get there and
how we decide what counts.

## 1. Where we actually are

| Finding | Consequence |
|---|---|
| `performance_metrics()` computed Sharpe as `((1+μ)^N − 1) / σ√N`. BTC buy & hold showed **Sharpe 21**. Fixed to `μ/σ·√N`. | Every Sharpe in the notebook, `docs/RESEARCH_FINDINGS.md`, `data/research_*.csv` and the class report before this fix is wrong. Positive ones were inflated, negative ones were clipped near −1/vol. Re-run before quoting any of them. |
| Notebook conclusions come from **125 days of BTC 1h** with parameters picked in-sample (e.g. "momentum L48, Sharpe 1.03"). | Not evidence. The sample is too short for a Sharpe estimate (SE ≈ 1/√0.34 yr ≈ 1.7) and the lookback was selected on the same data. |
| Phase 0 basket momentum (PIT top-20, 12-config walk-forward, volume-scaled costs): **OOS Sharpe −0.21, −95% drawdown.** | The only properly out-of-sample result we had, and it failed. Rejected in the journal. |
| New baselines on the daily panel (2021-06 → 2025-10, holdout locked): see table below. | Multi-horizon trend comes close to the target. Cross-sectional L/S and weekly reversal don't. |

Baselines (in-sample, pre-registered parameters, research cost model):

| Run | Sharpe | Sharpe @2x cost | Max DD | Beta to BTC | Turnover/yr |
|---|---|---|---|---|---|
| BTC buy & hold (benchmark) | 0.74 | — | −77% | 1.00 | — |
| Trend, PIT top-20, naive sizing | 0.38 | 0.28 | −68% | 0.65 | 13.3 |
| **Trend, PIT top-20, book-vol sizing** | **0.49** | **0.41** | **−25%** | **0.20** | **3.7** |
| XS momentum L/S top-30 | −0.35 | −0.86 | −56% | −0.03 | 38 |
| XS weekly reversal L/S top-30 | −1.32 | −2.23 | −84% | 0.05 | 73 |
| Trend on 10 hand-picked majors, TWSQ engine (36 bps) | 1.18 | — | −21% | 0.33 | — |

The 10-majors number is inflated by **survivorship**: the list is today's
winners chosen with hindsight. It exists to check that TWSQ and the
vectorised engine agree (they do, within 0.01–0.06 Sharpe), not as a result.

### Walk-forward results (2026-12-05)

Folds: train 2y / test 6m, test span 2023-06-01 → 2025-11-01 (2.4 years). The holdout is still locked.
`python scripts/research_04_walkforward.py {trend|carry|combo}`.

| Run | OOS Sharpe | 2x cost | DSR (trials) | Max DD | Beta | CAGR | Verdict |
|---|---|---|---|---|---|---|---|
| Trend, 12-config grid (#11) | **1.15** | 1.08 | 0.898 (18) | −11% | 0.18 | 15% | Misses DSR by 0.002 |
| Funding carry, 9-config grid (#12) | 0.80 | −1.98 | 0.00 (9) | −4% | 0.00 | 0.9% | Fails; one good fold only |
| Trend + carry, 50/50 (#14) | **1.22** | n/a | 0.43 (29) | −6% | 0.09 | 8% | Fails DSR |
| BTC buy & hold, same window | 1.47 | — | — | — | 1.00 | — | Reference |

What this means:
- **Trend is robust to its parameters.** All 12 configs scored 0.94–1.57 on
  the test span, and walk-forward selection added nothing over the grid
  average (1.26). Next time, use one fixed config to save trials.
- **But it hasn't been tested out-of-sample in a bear market.** BTC did
  Sharpe 1.47 in the same window, and alpha vs BTC isn't significant
  (t = 0.43). Today the evidence says "low-beta, low-drawdown crypto
  exposure", not "alpha". The 2022 crash only appears in training windows.
- **Carry is dormant.** PnL is all funding (basis ≈ 0, so the hedge works).
  Funding paid 27% in 2021 and 8% in 2024, but almost nothing above the 20%
  APR entry threshold since 2025. Costs take about half of the funding
  (4 legs, ~33-day holds). It only becomes viable with cheaper execution
  (maker / VIP fees), which needs a new idea and a new grid.
- **The blend** reaches 1.22 Sharpe with −6% DD, mostly as a half-size trend
  book. Correlation between legs is 0.03, as hoped, but carry contributes little.
- DSR now uses the measured spread of Sharpe across the grid (Bailey &
  López de Prado), which penalises near-duplicate configs less than
  independent ideas. See `metrics.expected_max_sharpe`.

### Validation checks (2026-12-06)

`python scripts/research_05_robustness.py` runs these on the real panel, holdout excluded.
Output goes to `data/robustness/`. They're diagnostics, not new trials, so they aren't logged.

**Lookahead (looking into the future).**
| Check | Result |
|---|---|
| Truncation: cut data at 5 dates, recompute PIT universe, costs and weights; compare with the full-history run (12 trend + 9 carry configs, 105 pairs) | **0 differences** (max weight diff 0.0) |
| Execution lag: weights decided at close *t*, earn return *t+1* (`shift(1)` in `run_weights` / `run_carry`) | unit-tested |
| Trade 1 day later than the backtest assumes | Sharpe 1.16 → 1.14 (not fragile to fill timing) |
| Deliberate cheat (earn the same bar's return) | 1.45, so a timing bug would show up as a jump like this |
| Walk-forward picks the config on train data only; switch cost charged | unit-tested |
| Funding: a print at D+1 00:00 is booked to bar D and only enters the signal at D's close | unit-tested |

Not covered: **survivorship**. The panel lacks delisted coins, so the
universe "knows" which coins survived. This biases long books upward. Also,
the trend grid was designed after seeing the 2021-06 → 2025-10 in-sample
baseline, which overlaps the test span. The DSR trial count includes those runs,
but this is researcher-level leakage that no code test can remove. The holdout
is the clean test.

**Transaction costs.** Every backtest charges, per side and on every weight
change, 10 bps fee plus slippage scaled by 30-day USD volume (floor 20 bps, cap
200 bps). Names that leave the universe while held pay the cap. Carry pays spot
cost plus perp max(6 bps, half spot), on 4 legs, and gets funding from the
actual Binance prints.
| Trend WF book | x0 | x1 | x2 | x3 | x5 | flat 36 bps (TWSQ) |
|---|---|---|---|---|---|---|
| Sharpe | 1.23 | 1.16 | 1.09 | 1.02 | 0.88 | 1.14 |

Trend: 3.2x turnover/yr, about 28 bps paid per side, 0.9%/yr drag. Costs can
rise 10x before Sharpe falls under 0.5, so costs are not the risk here. Carry
(7d, 10% entry): gross Sharpe 5.95 → net −0.06, because costs (7.4%/yr)
equal the funding earned (7.3%/yr). Carry is a cost problem, not a signal problem.

**Overfitting.**
- PBO (CSCV, 12 configs, 12,870 splits): **37%**. Under 50% means picking the
  in-sample best beats a coin flip, but it isn't strong. The best in-sample config averages
  0.92 → 0.58 out of sample. P(OOS < 0.5) = 44%.
- Placebo (500 weekly-block shuffles of the exposure path, equal-weight top-20
  basket): random timing averages −0.15 (95th percentile 0.42). Strategy 1.17, p < 0.002.
- Decomposition: average exposure is only 19% (mostly cash), with BTC about 21% of the book.
  Trend-picked names held equal-weight at constant exposure: 1.06.
  Inverse-vol universe with the strategy's total-exposure timing: 0.42.
  **The edge is in the per-coin trend filter (which names to hold), not in
  market timing.**
- But **BTC alone at the same exposure: 1.47**. Sharpe doesn't depend on
  position size, so in this window holding about 19% BTC beat the strategy. The test span
  has no bear market, which is where trend should earn its keep. The holdout
  (2025-11 → 2026-11) is the only remaining unseen data.

### Holdout results (2026-12-06): trend fails

Three candidates were frozen on dev data first (`python scripts/research_06_holdout.py dev`), then run once on
2025-11-01 → 2026-12-05 (`... holdout`). It was a bear market: BTC fell from about $110k to $43k (−61%).

| Candidate | Dev Sharpe (2023-06 → 2025-10) | Holdout return | Holdout Sharpe | Max DD | BTC same window |
|---|---|---|---|---|---|
| A trend as-is (#19) | 1.15 | −12.0% | −0.89 | −13.6% | −60.7%, Sharpe −1.57 |
| B bigger sizing (#20) | 1.12 | −29.8% | −1.09 | −33.5% | |
| C BTC regime filter (#21) | 0.68 | −14.7% | −1.54 | −14.9% | |

- **Correction (2026-12-11):** stablecoins (RLUSD, U, BFUSD) had entered the universe in 2026, because the raw panel
  contained them. They are now excluded inside `universe_and_costs`. Corrected holdout: A −15.1% (Sharpe −0.96),
  B −27.3% (−1.03), C −13.3% (−1.27). Dev results are identical; the verdicts don't change.
- Trend did what a long/flat book should do in a crash: it lost 12% where BTC lost 61%. But it **lost
  money**, so it fails the target. It was whipsawed by the Mar–Apr and Aug–Sep 2026 bear rallies, then was
  long going into the Nov–Dec 2026 crash (−9% in five weeks).
- All three ideas are marked **rejected**. The holdout is spent for the trend family: any new trend
  variant is now in-sample on all data through 2026-12, so only forward paper trading can validate it.
- No strategy in the journal currently meets the Sharpe ≥ 0.5 target out of sample.

### Rebalancing premium (2026-12-06): fails on dev, not taken to holdout

`python scripts/research_07_rebalancing.py dev`, grid rebalance {1,7,30}d × short ratio {0.5,0.7,1.0}.
Long spot EW over PIT top-20 (coins with a perp), short perp basket held without rebalancing, reset quarterly.
- Walk-forward 2023-06 → 2025-10 (#22): **−31.7%, Sharpe −0.58**, max DD −38%, beta 0.28. Gross −9.4%/yr
  before 3.7%/yr of costs. The best config over the span was 0.03.
- An independent check gives the same answer. Rebalanced EW returned −37.6% against +7.5% for the drifting
  basket. The premium needs coins that mean-revert against each other. In 2023–25, winners kept winning
  (BTC dominance) and alts kept bleeding, so buying the losers was a steady loss.
- The holdout stays unused for this idea. Flipping the sign now would be data-mined, and it is
  essentially XS momentum, which was already rejected.

### Funding carry v2, maker execution (2026-12-06): passes dev, earns ~nothing on holdout

`python scripts/research_08_carry_v2.py dev|holdout`. Costs are maker: spot 10 bps and perp 4 bps per side.
Grid: lookback {7,14,30}d × entry {5,10,20}% APR. n_trials = 18 (carry v1's 9 included).

| | Return | Sharpe | 2x cost | Max DD | DSR | Gates |
|---|---|---|---|---|---|---|
| Dev 2023-06 → 2025-10 (#23) | +15.2% (6.0%/yr) | 5.69 | 4.32 | −1.1% | 0.99 | **pass** |
| Holdout 2025-11 → 2026-12 (#24) | +0.9% (0.8%/yr) | 2.25 | −0.42 | −0.5% | 0.36 | fail |

- During the holdout, funding was negative for the top-30 average in most quarters (−12% to −38% APR). The
  book stayed safe (worst DD −0.5% while BTC fell 61%), but gross funding was only 1.8%/yr and costs
  took 1.0%/yr. It earned less than a T-bill.
- Out of the grid, 6 of 9 configs were negative on the holdout. The 30d/5% config that walk-forward chose was the best one.
- Verdict: the edge is real but regime-dependent. It pays in bull markets, when leveraged longs pay high
  funding, and goes dormant in bear markets. Sharpe with rf = 0 overstates it: at about 6%/yr in good times
  versus about 4% cash, the excess return is small. Rejected. If revisited, do it forward-only (paper) with a
  rule to deploy capital only when trailing funding is high, and judge it against the cash yield.

### Bear-market ideas on perps (2026-12-11): both fail

`python scripts/research_09_bear_ideas.py dev|holdout`. The ideas were chosen knowing the holdout was a bear market, so the holdout
wasn't blind for them. The rule set before running: only ideas with dev Sharpe ≥ 0.5 and 2x-cost Sharpe ≥ 0.25 go to the holdout.

| Idea | Dev 2023-06 → 2025-10 | Holdout 2025-11 → 2026-12 | Verdict |
|---|---|---|---|
| D trend long/short (#25), 6 configs | +9.3%, Sharpe 0.29, 2x cost 0.15, DD −27% | not run (below bar) | rejected |
| F funding long/short (#26, #27), 4 configs | +35.2%, Sharpe 0.63, 2x cost 0.30, DD −30% | **−31.9%, Sharpe −1.05, DD −40%** | rejected |

- D: shorting downtrends adds little. Shorts get squeezed in rallies, and costs take a third of gross.
- F: the dev result came from one episode (crowded alts crashing in early 2025, +62% in one fold). On the holdout
  all 4 configs lost: crowded coins were squeezed in the Q2–Q3 2026 bear rallies, and 54x turnover cost 10.7%/yr.

### Equities, ensemble, hedge, leverage (2026-12-11)

Data: Yahoo total-return closes for 12 asset-class ETFs and 9 SPDR sectors, 2003 → 2026-12-10 (`data/equities/`).
Returns are in excess of 3m T-bills, with 5 bps per side and monthly rebalancing. Walk-forward uses 5y train / 1y
test, so the tests cover 2013-06 → 2025-10. The holdout (2025-11 → 2026-12) was **blind** for equities.
`python scripts/research_10_equities.py dev|holdout`, `python scripts/research_11_portfolio.py dev`.

| Idea | Dev Sharpe (12.4y) | Max DD | Beta SPY | Holdout | Verdict |
|---|---|---|---|---|---|
| E1 cross-asset TSMOM (#28) | 0.42 | −14% | 0.19 | not run | rejected |
| **E2 sector momentum (#29, #34)** | **0.55**, passes all gates | −34% | 0.88 | **+9.3%, Sharpe 0.60** (SPY 0.08, 60/40 −0.12) | **paper** |
| E3 risk parity (#30) | 0.41 | −20% | 0.29 | not run | rejected |
| Ensemble P0 equal risk (#31) | 0.45 | −17% | | not run | rejected |
| Ensemble P1 beta-hedged (#32) | −0.29 | −18% | | not run | rejected |
| Ensemble P2 hedged + 10% vol leverage (#33) | −0.42 | −47% | | not run | rejected |
| SPY / 60-40 (reference) | 0.76 / 0.77 | −34% / −22% | | 0.08 / −0.12 | |

- **E2 is the first idea to reach Sharpe ≥ 0.5 on data it had never seen.** It fails only the DSR and 2-year
  gates, which a 1.1-year holdout can't pass. Caveats: it is mostly equity beta (0.88), and over 2013–25 it lagged
  SPY risk-adjusted (0.55 vs 0.76). Its beta-hedged Sharpe was −0.29, so the evidence for *alpha* is weak. The
  holdout edge came from rotation in a flat market. On the holdout the 6-month versions lost (−0.9) and the
  12-month ones won; walk-forward chose 12m from the training data. Next step is paper:
  `python scripts/paper_02_equities.py`.
- **Hedging removes nearly all the return.** Every sleeve's beta-hedged Sharpe is about 0 except carry
  (1.11 on a 1%/yr return). Our strategies have been earning market exposure, not alpha.
- **Leverage scales returns and drawdowns, not Sharpe.** It only helps when the base Sharpe already
  clears the bar and financing (T-bills + 1%) is cheaper than the excess return. Levering the hedged
  ensemble turned −1.2%/yr into −4.7%/yr.
- **Ensembling helps only when the sleeves have edge of their own.** E1/E2/E3 are 0.6–0.8 correlated (all
  equity/bond beta), and the crypto sleeves had little capital before 2023.

### Three more crypto ideas (2026-12-12): all fail on dev

`scripts/research_12_crypto_ideas.py` (hourly data: `research_12_fetch_hourly.py`). Dev test span
2023-06 → 2025-10, perps, funding charged. None reached the holdout bar, so the holdout stays unused.

| Idea | Dev Sharpe | 2x cost | Return | Why it fails |
|---|---|---|---|---|
| G BTC/ETH trend long/short (#35) | 0.32 | 0.24 | +11.9% | loses in chop (2024Q2–Q3, 2025); BTC +303% same span |
| H short-term reversal L/S (#36) | −1.20 | −1.62 | −69.5% | negative before costs (−27.5%/yr): short-term winners kept winning |
| I BTC time-of-day (#37) | −3.60 | −7.12 | −66.8% | drift 2–3 bps/hour vs 12 bps round trip; costs 44%/yr |

Ranking of every crypto idea tested: none has both a dev Sharpe ≥ 0.5 and a positive holdout.
The closest is carry v2 (dev 5.69, holdout +0.9%), which only pays while funding is high; it
stays gated in the paper book.

### Momentum, order flow, positioning, on-chain (2026-12-12): one crypto survivor

`scripts/research_13_fetch_flow.py` (taker volumes for every perp; Binance daily metrics archive
for BTC/ETH: open interest, long/short ratios; CoinMetrics community on-chain for BTC/ETH), then
`scripts/research_13_crypto_flow.py`. Dev test span 2023-06 → 2025-10; holdout 2025-11 → 2026-12-10.

| Idea | Dev Sharpe | 2x cost | Holdout | Verdict |
|---|---|---|---|---|
| J short-term momentum L/S (#38) | −0.17 | −0.56 | not run | costs 15.7%/yr > gross 8.8% |
| K taker order flow L/S (#39) | 0.26 | −0.20 | not run | costs 13.4%/yr |
| **L fade retail positioning, BTC (#40, #42)** | **0.58** | 0.41 | **+44.9%, Sharpe 1.98, maxDD −8%** | **paper** |
| M BTC on-chain netflow / MVRV (#41, #43) | 0.88 | 0.78 | −8.0%, Sharpe −0.34 | rejected |

L: position on the BTC perp = clip(−z/2, −1, 1), z = 90-day z-score of log(retail long/short
account ratio), 25% target vol, gross ≤ 1. It shorts when retail is unusually long and buys when
retail is unusually short. Checks: no lookahead (truncation 0 diff; the 23:55 sample is before
the 00:00 decision); 1 day late still 1.16; placebo with the signal randomly shifted in time:
p = 0.04 dev, 0.02 holdout. Long/short split is balanced (holdout long 39% / short 60% of days),
beta −0.12. Weak spots: DSR (n = 8 configs, 1.1-year holdout), and "top traders" variants lost
everywhere, so the edge is one signal. M passed dev but its placebo p was 0.10 (mostly long BTC in
a bull) and it lost in the holdout.

### L diagnostics and kill rule (2026-12-19)

`scripts/research_14_l_diagnostics.py`, frozen config retail_fade_z90_BTC.

| | Dev 2023-06 → 2025-10 | Holdout 2025-11 → 2026-12 |
|---|---|---|
| Alpha / yr (Newey-West t) | +15.0% (1.39) | +32.5% (1.74) |
| Beta to BTC perp | −0.02 | −0.12 (t −2.0) |
| Gross pnl: static exposure / timing | −3.0% / +43.5% | +4.0% / +42.9% |
| Long days / short days pnl | +42.3% / −8.5% | +6.7% / +38.1% |
| Alpha after a BTC trend factor (t) | +13.7% (1.49) | +24.5% (2.05) |
| Corr(position, sign of 20d BTC return) | +0.57 | +0.66 |

- Not bear-market beta: static exposure explains +4% of the holdout's +47%; the rest is timing.
- But the timing overlaps short-term trend: the side that agrees with the market earns in each
  period, and L loads 0.34–0.68 on a BTC trend book. Some alpha remains after that factor.
- Neighbourhood (dev only, window 30/60/90/120/180): Sharpe 0.42/0.74/0.86/0.98/1.04, a rising
  plateau with 90 inside it. Every window was ~1.9 in dev's first half and negative in its second.
- DSR with N = 8 ideas taken to the holdout: 0.43 (0.76 with the textbook trial spread). Not
  significant after selection.

Kill rule, declared before the first paper decision (also in the journal, exp #42), on
non-backfilled scored days: any day, drawdown worse than −11% → close. At 8 weeks: return
< −5.7% → close; beta to BTC outside ±0.5 → close; implementation mismatch → fix and restart the
clock. Alpha ≤ 0 is not a kill at 8 weeks (67% of historical 56-day windows). At 6 months: Sharpe
< 0 or trend-adjusted alpha ≤ 0 → close. At 12 months: real money only with Sharpe ≥ 0.5, 2x-cost
Sharpe ≥ 0.25 and trend-adjusted alpha > 0.

### Paper trading (started 2026-12-11)

- L positioning: `scripts/paper_03_positioning.py` (frozen 2026-12-12, first bar 2026-12-12), ledger `data/paper/positioning_decisions.csv`, launchd `com.myfund.paper-positioning.plist` (00:20 UTC). Live input: Binance globalLongShortAccountRatio 5-min sample at 23:55, checked equal to the archive.

| Book | Runner | Ledger | Schedule (launchd template) |
|---|---|---|---|
| Crypto trend (lb 20/60/120, tv 0.2, top-10) + carry v2 gated on median funding ≥ 10% APR, 50/50 | `scripts/paper_01_forward.py` | `data/paper/decisions.csv` | `scripts/com.myfund.paper-forward.plist`, 00:30 UTC |
| Equities E2 (12m lookback, top 3 sectors) | `scripts/paper_02_equities.py` | `data/paper/equities_decisions.csv` | `scripts/com.myfund.paper-equities.plist`, 22:30 UTC |

The ledgers are append-only, and each row is stamped with when it was recorded. Rows written more than 36h after
their bar are flagged `backfilled`. Judge paper on tracking against the backtest over 4–8 weeks, not on its Sharpe.

## 2. What "Sharpe ≥ 0.5" means here

- **Net** of fees, slippage and (for perps) funding.
- **Out-of-sample**: a stitched walk-forward, the locked holdout, or paper.
  In-sample and TWSQ cross-check runs never count.
- Daily returns, `mean/std·√365`, rf = 0, on the capital the strategy needs
  (no leverage on spot books).
- It must also pass every **hard gate** below. Sharpe alone is easy to fake.

## 3. Metrics and gates

Every run is graded by `trading/research/metrics.py` (`scorecard()` +
`evaluate_gates()`), identically in scripts, the notebook and the UI.

| Gate | Threshold | Hard? | Why |
|---|---|---|---|
| Net Sharpe | ≥ 0.5 | yes | The target. |
| Sharpe with costs doubled | ≥ 0.25 | yes | Our cost model is an estimate. If doubling it kills the edge, the edge was in the cost assumption. |
| Deflated Sharpe (DSR) probability | ≥ 0.90 | yes | P(true Sharpe > what the best of *n_trials* random strategies would show). Penalises grid searches. `n_trials` = runs logged for the idea. |
| Max drawdown | ≥ −35% | yes | Survivable for a small fund; BTC itself did −77%. |
| Years with positive Sharpe | ≥ 60% | yes | Rejects one-lucky-year strategies. |
| History | ≥ 2 years | yes | Minimum for a daily Sharpe estimate. |
| \|Beta to BTC\| | ≤ 0.6 | no | If beta is high we're mostly holding BTC. Shown, doesn't block. |
| Annual turnover | ≤ 25x | no | Above this, costs dominate. Shown, doesn't block. |

Also reported: CAGR, vol, Sortino, Calmar, skew/kurtosis, PSR, alpha and its
t-stat vs BTC, Sharpe per calendar year, % positive months, cost drag.

**The DSR gate and data length.** A Sharpe estimate's t-stat is roughly
`Sharpe × √years`. At Sharpe 0.5 we need about 6.5 years for a 90% DSR with
one trial, and more with each extra trial. Our panel has 4.4 usable years. So
**either we extend history (Binance spot goes back to 2017–2019 for majors),
or we accept DSR ≥ 0.80 for a 0.5 Sharpe**. That's a team decision. The
threshold lives in `GATES` in `metrics.py`. **Decision (2026-12-06): no
history extension.** We judge on the 2021+ panel, walk-forward and the holdout.

## 4. Research protocol

```
idea ──► hypothesis written in journal (before any backtest)
     ──► in-sample on dev period 2021-06 → 2025-10, small pre-declared grid (≤ 12 configs)
     ──► walk-forward: re-fit on rolling 2y, test next 6m, stitch      [split=walk_forward]
     ──► TWSQ cross-check: same signal through Alpha.run_backtest      [split=twsq, gap ≤ 0.2]
     ──► holdout 2025-11 → 2026-11, ONCE, when nothing more will change [split=holdout]
     ──► paper 4–8 weeks: judged on tracking vs backtest, not on Sharpe [split=paper]
     ──► live, tiny size
```

Rules:
1. **Log every run, including failures.** `n_trials` comes from the log, and
   the DSR depends on it. Quick runs in the UI are only counted if you press
   *Log to journal*.
2. **Parameters are declared before the run**: in the script or the UI,
   never adjusted after looking at the result and re-run as "the same" test.
3. **Holdout is touched once per idea.** If you then change the strategy, the
   holdout is spent and the result is in-sample.
4. **Point-in-time universe only.** Never a hand-picked coin list for research
   results.
5. Costs: research model is 10 bps fee + ADV-scaled slippage (20 bps floor,
   200 bps cap) per side. TWSQ default is 26 bps + 10 bps slippage. A strategy
   should survive both.

## 5. Roadmap, by likelihood of reaching 0.5

**P0: Data (do first, ~1 day).**
- Extend the daily panel back to 2018 (`crypto_11 --start 2018-01-01`). That
  covers the 2018 and 2022 bear markets and makes the DSR gate reachable.
- Add delisted coins (the panel note says they're missing). Without them,
  any long book looks better than it was.
- Pull perp funding-rate history (CCXT `fetchFundingRateHistory`) for P2.

**P1: Multi-horizon trend, long/flat, spot (closest: 0.49 in-sample).**
- One pre-declared grid: lookback sets {(20,60,120), (30,90,180), (60,120)}
  × target vol {0.2, 0.3} × universe {PIT top-10, top-20} = 12 configs. Walk-forward.
- One extra hypothesis: hold alts only while BTC's own trend is up (a regime
  filter). Log it as a separate idea.
- Spot-only, so it runs on TWSQ/Kraken today (`BasketTrendAlpha`).
- Literature on crypto time-series momentum suggests 0.5–1.0 net Sharpe; our
  in-sample 0.49 with −25% DD is consistent with the low end.

**P2: Funding/basis carry, market neutral (perps).**
- Long spot / short perp on coins with persistently positive funding.
  Historically high Sharpe, compressed since 2024, and largely uncorrelated
  with trend.
- Combining two uncorrelated streams helps a lot:
  `S = √(S1² + S2²)` at zero correlation, so two 0.4 Sharpe books give 0.57.
  **This is the most reliable route to 0.5**, more than squeezing P1.
- Needs a venue that supports shorts. TWSQ's live path doesn't guarantee
  them, so this needs its own execution adapter.

**P3: Cross-sectional momentum, residualised.**
- The plain L/S version failed (−0.35). Try a beta-hedged residual return
  ranking, 60–90d lookback, monthly rebalance. Low priority.

**Drop:** weekly cross-sectional reversal (73x/yr turnover, costs eat it),
JIT liquidity fade (already rejected), single-asset 1h signals at 20 bps.

**Portfolio step:** once two ideas each pass walk-forward on their own,
combine them with risk-parity weights. Log the combination as its own idea,
since choosing the weights is another trial.

## 6. Tools

| What | Where |
|---|---|
| Scorecard + gates | `trading/research/metrics.py` |
| Journal (ideas, runs, gates, equity CSVs, git SHA) | `trading/research/journal.py` → `data/research_journal.db`, `data/journal/<id>/` |
| Panel strategies + cost model | `trading/research/candidates.py` |
| Seed baselines | `python scripts/research_01_baselines.py` (add `--holdout` only when ready) |
| TWSQ cross-check | `python scripts/research_02_twsq_confirm.py [--taker-fee 0.001 --slip 0.0005]` |
| TWSQ alpha (same signal code) | `trading/twsq_alphas.py::BasketTrendAlpha` |
| UI | `streamlit run app.py` → **Research Lab** page |

Logging a run from a notebook:

```python
from trading.research.journal import Journal
j = Journal()
idea = j.add_idea("BTC regime filter on trend", "Alts trend only when BTC trends", tags="trend")
res = j.log_run(idea, "regime_v1", net_ret, periods_per_year=365, split="walk_forward",
                params={...}, gross_ret=gross, turnover=turnover, benchmark_ret=btc_ret)
res.passed, res.gates["dsr"]
```

## 7. Known gaps

- The panel misses delisted coins, so long-only results are biased upward.
- L/S results use spot prices as a perp proxy and ignore funding.
- TWSQ's backtester fills market orders at the signal bar's close plus slip,
  same as the vectorised engine. Real fills happen later, so expect some decay
  in paper.
- `data/research_journal.db` is SQLite. If the team shares it via git, expect
  merge conflicts; one person (or a shared drive) should own the file.
