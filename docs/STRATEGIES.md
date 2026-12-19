# Strategy catalog

All live paper strategies are **long-only**:  
`BUY` = target a notional long position, `SELL` = flat (exit / no position).

Research signals may be signed `{-1, 0, +1}`; the paper engine maps positive → long and non-positive → flat.

Costs used in research backtests follow the class brief: **20 bps** all-in for market orders (7 bps commission + 13 bps slippage).

---

## 1. `moving_average`

**Idea.** Classic trend filter: compare the latest close to a simple moving average.

**Rule.**
- Long if `close > MA(window)`
- Flat otherwise

**Default parameters.**
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `window` | 20 | MA length in bars |
| `notional` | 1000 | USDT size when long |

**Needs volume?** No.

**Intuition.** Captures medium-term drift; slow and stable, but lags turning points.

---

## 2. `momentum` (H1)

**Idea.** Longer-horizon continuation: assets that rose over the lookback keep rising.

**Rule.**
- Long if return over `lookback` bars is positive
- Flat if that return is negative or zero

**Default parameters.**
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `lookback` | 48 | Horizon in bars (48 × 1h ≈ 2 days) |
| `notional` | 1000 | USDT size when long |

**Needs volume?** No.

**Intuition.** Course “momentum on longer horizons.” On recent BTC 1h samples this was the strongest standalone Sharpe after 20 bps costs — but results did **not** transfer cleanly to ETH/SOL, so treat as in-sample until walk-forward validated.

---

## 3. `reversal` (H2)

**Idea.** Short-horizon mean reversion: fade the most recent move.

**Rule.**
- Long if return over `lookback` bars is negative (buy the dip)
- Flat if that return is positive

**Default parameters.**
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `lookback` | 1 | Usually 1 bar |
| `notional` | 1000 | USDT size when long |

**Needs volume?** No.

**Intuition.** Course “reversal on shorter horizons.” After realistic costs it has been weak on crypto 1h in our scans (high turnover).

---

## 4. `jit_liquidity` (H4 — just-in-time liquidity fade)

**Idea.** Temporary liquidity / forced-flow dislocation: when volume spikes together with an extreme price move (liquidation- or aggression-like), fade the move for a few bars.

**Rule.**
1. Volume spike: `volume > vol_mult × rolling_median(volume)`
2. Extreme move: `|return|` above a rolling quantile (`move_quantile`)
3. On event: take the opposite sign of the move and hold for `hold_bars`
4. If no active event → flat

**Default parameters.**
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `vol_window` | 48 | Window for median volume / move threshold |
| `vol_mult` | 3.0 | Spike multiple vs median |
| `hold_bars` | 3 | How long to keep the fade |
| `move_quantile` | 0.90 | How extreme the return must be |
| `notional` | 1000 | USDT size when long |

**Needs volume?** Yes.

**Intuition.** Microstructure / “fire sale” story: JIT or forced liquidity creates a short-lived dislocation that mean-reverts once the flow ends. In our BTC/ETH/SOL 1h grids this hypothesis has **not** cleared 20 bps costs yet — kept for research and stress-testing.

---

## 5. `quiet_burst` (H7 — quiet → burst momentum)

**Idea.** Cousin of JIT, opposite timing: after a quiet volume regime, a sudden burst plus direction continues briefly (liquidity arrives to facilitate the move).

**Rule.**
1. Recent tape was quiet (avg volume ≤ median over `quiet_window`)
2. Current bar is a burst (`volume > burst_mult × median`)
3. Take short-horizon momentum over `mom_lookback`
4. Hold for `hold_bars`
5. Only stay long when the signed signal is positive; otherwise flat

**Default parameters.**
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `quiet_window` | 24 | Quiet-regime lookback |
| `burst_mult` | 3.0 | Burst threshold (grid favorite on BTC 1h) |
| `mom_lookback` | 3 | Direction window at burst |
| `hold_bars` | 4 | Holding period after burst |
| `notional` | 1000 | USDT size when long |

**Needs volume?** Yes.

**Intuition.** Sparse trades, small positive Sharpe on BTC in-sample; weak/negative on ETH/SOL. Useful as a satellite sleeve, not as a standalone book.

---

## 6. `ensemble` (weighted combination)

**Idea.** Course-style weighting: combine several signals instead of relying on one.

**Components.**
- `momentum`
- `quiet_burst`
- `reversal`

**Rule.**
1. Compute each component’s latest signed value in `{-1, 0, +1}`
2. Form score = weighted average using `w_momentum`, `w_quiet_burst`, `w_reversal` (weights are normalized; need not sum to 1)
3. Long if `score > 0`, else flat

**Default parameters.**
| Parameter | Default | Meaning |
|-----------|---------|---------|
| `w_momentum` | 0.75 | Relative weight |
| `w_quiet_burst` | 0.25 | Relative weight |
| `w_reversal` | 0.00 | Relative weight (research: reversal hurt net Sharpe) |
| `mom_lookback` | 48 | Momentum horizon |
| `rev_lookback` | 1 | Reversal horizon |
| `burst_mult` / `hold_bars` / `burst_mom_lookback` | 3 / 4 / 3 | Quiet-burst settings |
| `notional` | 1000 | USDT size when long |

**Needs volume?** Yes (because of `quiet_burst`).

**Intuition.** Equal-weighting including reversal was near zero / negative after costs. Grid and Sharpe-based weighting both collapsed toward **momentum-dominated** blends. The ensemble is the right abstraction for the class “weighting” section; keep monitoring whether a non-zero `quiet_burst` weight adds robustness out of sample.

---

## Research-only hypotheses (not separate paper strategies)

These appear in `hypothesis_tournament()` / the notebook:

| ID | Name | Summary |
|----|------|---------|
| H3 | Volume conditioning | Keep reversal only on low volume; momentum only on high volume |
| H5 | Session momentum | Momentum only on weekdays or only on weekends (UTC) |
| H6 | High-vol reversal | Reversal only when realized volatility is elevated |

---

## How signals become trades

```
market data → strategy signal (BUY/SELL)
           → risk manager (size / kill switch / limits)
           → paper (or later live) execution
```

Strategies never talk to the exchange directly. Change economics by editing risk limits and costs, not by putting broker logic inside the alpha.
