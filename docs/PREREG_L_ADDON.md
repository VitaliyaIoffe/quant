# Pre-registration: does retail positioning improve a plain BTC trend strategy?

Version 1, written 2026-12-26, before any task-2-to-6 code was written or run.
Registered in `data/research_journal.db` (idea "L add-on: retail-positioning residual on top of BTC 20-day trend",
with this file's sha256). Any later change becomes a new version with a dated changelog at the bottom. The old
text stays.

## What has already been seen (disclosure)

- L (frozen 2026-12-12): dev 2023-06-01 → 2025-10-31 Sharpe 0.86; holdout 2025-11-01 → 2026-12-10 +53.6%, Sharpe 2.20.
- 20-day sign momentum sized like L: holdout +85.4%, Sharpe 2.04; dev Sharpe 0.59.
- The residual signal defined below, traded alone: dev Sharpe 0.98, holdout 0.30.
- The B and C weights (0.75/0.25, halving) were set by the reviewer, not fitted. A, B and C have never been run.
- The holdout has been used. Every result on it is labelled **exploratory**. The only clean data is after a rule's
  freeze date: 2026-12-12 for L, and the approval date of this document for A, B and C.

## Hypothesis

H1: at equal risk, after costs, B (0.75 × trend + 0.25 × positioning residual) has a higher mean daily net return
than A (trend alone). H0: it doesn't.

## Fixed definitions (no parameter search; nothing below is tuned)

- **Market and data:** Binance USDT-M BTC perpetual, daily bars stamped with their open time; bar D closes at
  D+1 00:00 UTC. The ratio is the all-account long/short ratio (`count_long_short_ratio`), sampled at D 23:55 UTC.
- **Timing:** a decision at the close of bar D uses data up to bar D. The position is held over bar D+1 and pays
  the funding prints in (D+1 00:00, D+2 00:00]. Longs pay positive funding.
- **Costs:** 6 bps per side on every change in position, plus actual funding. Everything is also reported at
  15 bps.
- **Crowd signal:** s_D = −z_D, where z is the 90-observation z-score (at least 45 observations, ddof 1) of
  log(ratio).
- **Residual signal R:** each day D, fit an OLS (with intercept) of s on BTC perp returns over the past 1, 3, 7
  and 20 days.
  - The fit uses the 365 days ending D−1, only rows with no missing values, and needs at least 200 such rows.
  - R_D = (s_D − x_D·β) / (std of the in-window residuals).
  - The traded form is clip(R/2, −1, 1). R = 0 when it can't be computed.
  - This is exactly the definition in `research_15_l_robustness.py`.
- **A:** sign(close_D / close_{D−20} − 1), taking values in {−1, 0, +1}.
- **B:** 0.75·A + 0.25·clip(R/2, −1, 1).
- **C:** A × 0.5 if sign(R) = −sign(A) and R ≠ 0; otherwise A.
- **L:** the frozen rule, unchanged.
- **Base sizing (step 1, identical to L):**
  - weight = signal × 0.25 / σ30, where σ30 is the annualised 30-day vol of daily returns (at least 15 observations);
  - gross capped at 1;
  - 5% no-trade buffer.
- **Equal-risk overlay (step 2):**
  - k_D = 0.20 / σ̂_D, where σ̂_D is the annualised std of the book's own step-1 net daily returns over the
    90 days ending D (at least 60 observations); k is capped at 3;
  - final weight = k_D × step-1 weight, with gross capped at 2, then the 5% buffer applied again;
  - costs and funding are charged on the final weights;
  - before σ̂ exists, the book is flat;
  - trailing data only.
- **Metrics, per span:**
  - total return, annualised Sharpe (mean/std × √365) and max drawdown;
  - realised annual vol, average gross exposure and turnover (sum of |Δweight| per year);
  - episode count, where an episode is a run of consecutive days with the same non-zero position sign.
- **Difference test:** d_t = net_B,t − net_A,t (and C − A), each span separately.
  - Mean of d, annualised (× 365).
  - 95% confidence interval from a circular block bootstrap: block length 20 days, 10,000 resamples, seed 16,
    percentile interval.

## Tasks and the variants each one runs

Every run is logged in the journal.
- Dev runs are labelled `in_sample`.
- Holdout runs are labelled `exploratory`, a new split that doesn't count as out-of-sample.
- Paper runs are labelled `paper`.
- `n_trials` counts the distinct rules run under this idea.

1. **Audit:** done. The audit passed.
2. **Fair comparison:** L and A, each in its native sizing and at equal risk.
   - Report gross exposure, realised vol, return, Sharpe, max drawdown and turnover, for dev and holdout.
   - These are baselines, not trials.
3. **Add-on test:** A, B and C at equal risk, for dev and holdout, at 6 and 15 bps; B − A and C − A with
   bootstrap intervals.
   - Trials: B and C (2).
4. **Max-statistic permutation:**
   - **Ideas included:** every journal idea with a walk-forward or holdout run whose final daily weights can be
     rebuilt from code and data in the repo. Each idea uses the config it took into the holdout, or, if it never
     reached the holdout, the config its walk-forward chose for the last dev fold. Any idea that can't be included
     is listed with the reason.
   - **Each draw:** every idea's final weight matrix is circularly shifted by the same random offset
     u ∈ [60, n−60] days against fixed returns. Each idea's net holdout Sharpe is recomputed at its own costs, and
     the maximum across ideas is kept.
   - **Size:** 1,000 draws, seed 16.
   - **Statistic:** p = (1 + #{max ≥ L's real holdout Sharpe}) / 1,001. The same test is repeated on dev.
   - No new trials.
5. **Basket:**
   - **Candidates:** every Binance USDT-M perp listed by 2022-06-01 that isn't a stablecoin and has at least
     300 days of ratio history before 2023-06-01. Delisted perps are included if their archives still exist.
   - **Ranking:** mean daily perp quote volume over the 90 days ending 2023-05-31.
   - **Selection:** the top 10. If a coin fails the history rule, the next coin in rank takes its place.
   - **After selection:** the list is fixed. A coin that is later delisted goes flat from its last bar.
   - **Per coin:**
     - L unchanged, on the coin's own ratio;
     - A and B, built from the coin's own returns and ratio;
     - each at equal risk;
     - basket = equal-weight average of the per-coin books.
   - **Reported:**
     - per-coin and basket statistics for dev and holdout;
     - average pairwise correlation ρ̄ of the per-coin daily returns, for L and for d_i;
     - N_eff = N / (1 + (N−1)·ρ̄);
     - the pooled basket d with a bootstrap interval for dev, holdout and both combined.
   - Trial: basket B (1).
6. **Paper tracking:**
   - **Script:** appends L (frozen, unchanged), L at equal risk, A at equal risk and B at equal risk to its own
     ledger every day from the freeze date, and scores them.
   - **Power:** μ̂ and the Newey–West long-run σ̂ (20 lags) of d = B − A, taken from dev.
     - n = ((1.645 + 0.842)·σ̂ / μ̂)² days, for 80% power at a one-sided 5% level.
     - Also reported with μ̂ taken from the holdout and with μ̂ halved.
   - **Paper test:** after n days, a one-sided test of mean d > 0, with the same bootstrap.

## Pass/fail criteria (primary: B − A, BTC, 6 bps)

| Verdict | Condition |
|---|---|
| **Adds value** (provisional until the paper test) | the dev 95% CI lower bound for B − A > 0 **and** the holdout point estimate > 0 (exploratory) **and** the dev+holdout pooled basket CI lower bound > 0 **and** both point estimates still > 0 at 15 bps |
| **No evidence** | the dev point estimate of B − A ≤ 0 **or** the pooled basket point estimate ≤ 0 |
| **Inconclusive** | anything else |

- C is secondary. It's reported with the same statistics but doesn't change the verdict.
- Max-statistic test (task 4): L passes if p < 0.05 on the holdout. This is reported separately from the verdict.
- **Trial count used from now on:** the journal holds 19 crypto ideas and 24 in all. This idea makes 20 and 25.
  Every DSR from here on uses N = 20, with 25 reported alongside. The earlier "15" was an undercount.

## Known weaknesses, stated in advance

- Dev and holdout are both contaminated for R, because its stand-alone Sharpe was already seen. Only paper data
  can confirm.
- B differs from A by only 25% of the signal, so the difference has low power. A null result is likely, even if
  the effect exists.
- With a 20% vol target and a 2× gross cap, both books are levered relative to L's native sizing.
