#!/usr/bin/env python3
"""Phase 0: honest-universe walk-forward for crypto basket momentum.

Gate: stitched out-of-sample Sharpe >= 0.30 after volume-scaled costs.
Nothing in Phases 1-6 should start if this gate fails.

Writes:
  data/basket_momentum/ohlcv_1d.pkl
  data/basket_momentum/walkforward_folds.csv
  data/basket_momentum/oos_equity.csv
  data/basket_momentum/summary.csv
  data/research_plots/basket_momentum_phase0_oos.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from trading.crypto.market import make_exchange
from trading.research.basket_momentum import (
    BIASED_UNIVERSE,
    DEFAULT_GRID,
    GATE_OOS_SHARPE,
    BasketParams,
    daily_sharpe,
    equal_weight_pit_buyhold,
    list_spot_usdt_symbols,
    drop_non_crypto_columns,
    load_or_fetch_panel,
    run_basket_backtest,
    summarize_liquidity,
    walk_forward_basket,
)


def _plot_oos(wf, bh: pd.Series, biased_eq: pd.Series, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot((1.0 + wf.oos_net).cumprod(), label="PIT momentum WF OOS")
    bh_oos = bh.reindex(wf.oos_net.index).fillna(0.0)
    ax.plot((1.0 + bh_oos).cumprod(), label="PIT equal-weight buy&hold")
    biased_oos = biased_eq.reindex(wf.oos_net.index)
    if biased_oos.notna().any():
        biased_oos = biased_oos / float(biased_oos.dropna().iloc[0])
        ax.plot(biased_oos, label="Hindsight 10-coin (best original setting)")
    ax.axhline(1.0, color="black", lw=0.6)
    ax.set_title("Phase 0 basket momentum — stitched out-of-sample equity")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--universe-n", type=int, default=20)
    parser.add_argument("--min-adv", type=float, default=50_000.0)
    parser.add_argument("--train-days", type=int, default=730)
    parser.add_argument("--test-days", type=int, default=182)
    parser.add_argument("--max-symbols", type=int, default=0, help="0 = all USDT spot candidates")
    parser.add_argument("--cache", default="data/basket_momentum/ohlcv_1d.pkl")
    parser.add_argument("--gate", type=float, default=GATE_OOS_SHARPE)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    cache = Path(args.cache)
    if args.refresh and cache.exists():
        cache.unlink()

    if cache.exists():
        payload = pd.read_pickle(cache)
        closes, volume = payload["close"], payload["volume"]
        print(f"Loaded cache {cache} ({closes.shape[1]} coins)")
    else:
        exchange = make_exchange("binance")
        symbols = list_spot_usdt_symbols(exchange)
        print(f"Candidate USDT spot symbols: {len(symbols)}")
        closes, volume = load_or_fetch_panel(
            exchange,
            symbols,
            start=args.start,
            cache_path=cache,
            max_symbols=args.max_symbols or None,
        )
    closes = closes[closes.index >= pd.Timestamp(args.start, tz="UTC")]
    volume = volume.reindex_like(closes)
    closes, volume = drop_non_crypto_columns(closes, volume)
    print(f"Panel {closes.shape[0]} days x {closes.shape[1]} coins, {closes.index.min().date()} → {closes.index.max().date()}")

    print("\n=== Walk-forward on point-in-time universe (train selects 1 of 24 settings) ===")
    wf = walk_forward_basket(
        closes,
        volume,
        train_days=args.train_days,
        test_days=args.test_days,
        universe_n=args.universe_n,
        min_adv_usd=args.min_adv,
        gate=args.gate,
    )
    if wf.folds.empty:
        raise SystemExit("Walk-forward produced no folds — check data coverage")
    print(wf.folds.to_string(index=False))
    oos_sharpe = daily_sharpe(wf.oos_net)
    print(f"\nStitched OOS Sharpe: {oos_sharpe:.2f}  (gate {args.gate:.2f})")
    print(f"Stitched OOS total return: {(1.0 + wf.oos_net).prod() - 1.0:.1%}")
    print(f"Cost drag (OOS): {wf.oos_cost.sum():.1%} of capital (sum of daily cost returns)")

    bh = equal_weight_pit_buyhold(
        closes, volume, universe_n=args.universe_n, min_adv_usd=args.min_adv
    )
    bh_oos = bh.reindex(wf.oos_net.index).fillna(0.0)
    print(f"PIT equal-weight buy&hold OOS Sharpe: {daily_sharpe(bh_oos):.2f}")

    print("\n=== Diagnostic: original 10-coin list, original best setting (not the gate) ===")
    original = BasketParams(lookback=90, top_k=3, rebal_days=14, trend_filter=True)
    biased = run_basket_backtest(
        closes,
        volume,
        original,
        static_universe=BIASED_UNIVERSE,
        min_adv_usd=0.0,
    )
    biased_oos = biased.net_ret.reindex(wf.oos_net.index)
    print(f"Hindsight-10 {original.label()} full-sample Sharpe {daily_sharpe(biased.net_ret):.2f}")
    print(f"Hindsight-10 same OOS window Sharpe {daily_sharpe(biased_oos):.2f}")

    print("\n=== Diagnostic: original setting on the honest PIT universe ===")
    honest_fixed = run_basket_backtest(
        closes,
        volume,
        original,
        universe_n=args.universe_n,
        min_adv_usd=args.min_adv,
    )
    honest_oos = honest_fixed.net_ret.reindex(wf.oos_net.index)
    print(f"PIT-20 {original.label()} full-sample Sharpe {daily_sharpe(honest_fixed.net_ret):.2f}")
    print(f"PIT-20 same OOS window Sharpe {daily_sharpe(honest_oos):.2f}")

    liq = summarize_liquidity(honest_fixed)
    if not liq.empty:
        print(f"Mean liquidity tier of holdings (1=most liquid): {liq['mean_tier'].mean():.2f}")

    out_dir = cache.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    wf.folds.to_csv(out_dir / "walkforward_folds.csv", index=False)
    pd.DataFrame(
        {
            "net_ret": wf.oos_net,
            "gross_ret": wf.oos_gross.reindex(wf.oos_net.index),
            "cost_ret": wf.oos_cost.reindex(wf.oos_net.index),
            "equity": (1.0 + wf.oos_net).cumprod(),
        }
    ).to_csv(out_dir / "oos_equity.csv")
    summary = pd.DataFrame(
        [
            {
                "gate": args.gate,
                "gate_passed": wf.gate_passed,
                "oos_sharpe": oos_sharpe,
                "oos_total_return": float((1.0 + wf.oos_net).prod() - 1.0),
                "oos_cost_sum": float(wf.oos_cost.sum()),
                "ew_pit_bh_oos_sharpe": daily_sharpe(bh_oos),
                "hindsight10_oos_sharpe": daily_sharpe(biased_oos),
                "pit_fixed_original_oos_sharpe": daily_sharpe(honest_oos),
                "n_folds": int(len(wf.folds)),
                "n_coins": int(closes.shape[1]),
                "universe_n": args.universe_n,
                "note": "USD volume proxy for market cap; delisted-from-Binance names still missing",
            }
        ]
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    if not liq.empty:
        liq.to_csv(out_dir / "liquidity_holdings.csv", index=False)

    _plot_oos(
        wf,
        bh,
        biased.equity,
        Path("data/research_plots/basket_momentum_phase0_oos.png"),
    )

    print("\n" + "=" * 60)
    if wf.gate_passed:
        print(f"GATE PASS  OOS Sharpe {oos_sharpe:.2f} >= {args.gate:.2f}")
        print("Phase 1 (momentum residuals) may start.")
    else:
        print(f"GATE FAIL  OOS Sharpe {oos_sharpe:.2f} < {args.gate:.2f}")
        print("Stop. Do not start Phase 1 until the universe, costs, or signal are rethought.")
    print("=" * 60)


if __name__ == "__main__":
    main()
