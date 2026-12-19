# Research findings — Statistical Arbitrage in Cryptocurrencies

Class-project summary for Wall Street Quants. Costs: **20 bps** (7 fee + 13 slippage). Venue: Binance public OHLCV via CCXT. Primary sample: **BTC/USDT 1h**.

## Ranking (qualitative)

| Rank | Hypothesis / strategy | Verdict |
|------|------------------------|---------|
| 1 | H1 momentum L48 (`momentum`) | Primary candidate |
| 2 | H7 quiet-burst (`quiet_burst`) | Small positive sleeve |
| 3 | Ensemble 0.75 / 0.25 / 0 | Momentum-dominated blend |
| — | H2 reversal | Usually dies after costs |
| — | H4 JIT fade (`jit_liquidity`) | Rejected (1h and 5m/15m) |

## Key results

1. **Momentum L48** is the strongest unconstrained signal on BTC 1h net of 20 bps.
2. **JIT liquidity fade** is negative on 1h and remains negative on **5m/15m**; a **dollar-volume** spike proxy (liquidation stand-in) does not flip the sign.
3. **Ensemble search** prefers high momentum weight and **zero reversal**. Equal-weight ensembles underperform.
4. **ETH/SOL** do not cleanly confirm BTC momentum — do not assume cross-asset robustness without more work.
5. **Walk-forward**: full-sample strength can coexist with **negative stitched OOS**. Treat WF as a gate before sizing up paper capital.

## Artifacts

| Artifact | Path |
|----------|------|
| Notebook | `notebooks/stat_arb_crypto_research.ipynb` (§9 conclusions) |
| Strategy catalog | `docs/STRATEGIES.md` |
| Walk-forward | `python scripts/crypto_07_walkforward.py` |
| Class HTML report | `python scripts/crypto_09_class_report.py` → `data/reports/` |
| JIT short TF | `python scripts/crypto_10_jit_short_tf.py` |
| Plots | `data/research_plots/` |

## Paper trading implication

Run **momentum** and **ensemble** paper profiles only. Keep kill switch / daily loss / drawdown limits armed. Do not enable live until walk-forward and multi-week paper equity look coherent.
