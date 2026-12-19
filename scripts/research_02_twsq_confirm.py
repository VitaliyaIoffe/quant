#!/usr/bin/env python3
"""Confirm a candidate in the TWSQ backtester and log it to the journal.

Runs ``BasketTrendAlpha`` through ``Alpha.run_backtest`` (TWSQ's own fills,
fees and slippage) and, on the same symbols and dates, the vectorised
research engine. Both are logged under the same idea (split="twsq") so the UI
shows them side by side. A large gap between them means the research engine
is missing something (costs, fills, data) and its numbers can't be trusted.

    python scripts/research_02_twsq_confirm.py --start 2022-06-01 --end 2025-10-31

Defaults use TWSQ's own costs (26 bps taker + 10 bps slippage per side),
which are harsher than the research cost model.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TWSQROOT", str(ROOT / "data" / "twsq"))

# TWSQ's progress bar calls os.get_terminal_size(), which raises without a
# TTY (cron, CI, Streamlit). Fall back to a fixed width instead of crashing.
_real_terminal_size = os.get_terminal_size


def _terminal_size(*args):
    try:
        return _real_terminal_size(*args)
    except OSError:
        return os.terminal_size((120, 40))


os.get_terminal_size = _terminal_size

from trading.research.candidates import (  # noqa: E402
    DAYS, TrendParams, btc_buy_hold, run_weights, trend_weights, universe_and_costs,
)
from trading.research.journal import Journal  # noqa: E402
from trading.twsq_alphas import BasketTrendAlpha  # noqa: E402

IDEA = "Multi-horizon trend, top-20 basket (long/flat)"
SYMBOLS = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "BNB/USDT",
           "DOGE/USDT", "ADA/USDT", "LINK/USDT", "AVAX/USDT", "LTC/USDT")
PANEL = ROOT / "data" / "basket_momentum" / "ohlcv_1d.pkl"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2022-06-01")
    ap.add_argument("--end", default="2025-10-31")
    ap.add_argument("--capital", type=float, default=10_000.0)
    ap.add_argument("--taker-fee", type=float, default=None, help="e.g. 0.001 = 10 bps; default TWSQ 26 bps")
    ap.add_argument("--slip", type=float, default=None, help="default TWSQ 10 bps")
    ap.add_argument("--db", default=None)
    args = ap.parse_args()

    params = TrendParams(universe_n=len(SYMBOLS))
    alpha = BasketTrendAlpha.run_backtest(
        start_ts=args.start, end_ts=args.end, freq="1d", name="basket_trend",
        taker_fee=args.taker_fee, slip=args.slip,
        symbols=SYMBOLS, capital=args.capital, **params.to_dict(),
    )
    # pos_pnl["pnl"] is per-period PnL; "port_val" is its running sum.
    pp = alpha.pos_pnl
    pnl = pp["pnl"].astype(float)
    pnl.index = pd.to_datetime(pnl.index, utc=True)
    drift = abs(float(pp["port_val"].iloc[-1]) - float(pp["pnl"].sum()))
    if drift > 1e-6 * max(args.capital, 1.0):
        raise RuntimeError(f"TWSQ pnl does not sum to port_val (drift {drift:.4f}); check its output format")
    twsq_ret = (pnl / args.capital).rename("net_ret")
    orders = getattr(alpha, "orders", None)
    n_orders = 0 if orders is None else len(orders)

    # Same symbols / dates in the vectorised engine (research cost model)
    payload = pd.read_pickle(PANEL)
    closes = payload["close"][list(SYMBOLS)]
    volume = payload["volume"][list(SYMBOLS)]
    univ, cost = universe_and_costs(closes, volume, universe_n=len(SYMBOLS))
    run = run_weights(closes, trend_weights(closes, univ, params), cost)
    idx = run.net_ret.index[(run.net_ret.index >= twsq_ret.index.min()) & (run.net_ret.index <= twsq_ret.index.max())]
    btc = btc_buy_hold(payload["close"])

    j = Journal(args.db) if args.db else Journal()
    idea_id = j.add_idea(IDEA, "see baselines script")
    fee_desc = f"TWSQ taker {args.taker_fee or 0.0026:.4f} + slip {args.slip or 0.001:.4f} per side"
    common = dict(periods_per_year=DAYS, split="twsq", params={**params.to_dict(), "symbols": SYMBOLS},
                  universe="10 majors (fixed list)", timeframe="1d")
    t = j.log_run(idea_id, "trend_book_vol_majors_TWSQ", twsq_ret,
                  benchmark_ret=btc.reindex(twsq_ret.index), engine="twsq", cost_model=fee_desc,
                  extra_metrics={"twsq_orders": float(n_orders)}, **common)
    v = j.log_run(idea_id, "trend_book_vol_majors_vectorized", run.net_ret.loc[idx],
                  gross_ret=run.gross_ret.loc[idx], turnover=run.turnover.loc[idx],
                  benchmark_ret=btc.reindex(idx), engine="vectorized",
                  cost_model="fee 10bps + ADV-scaled slippage", **common)
    gap = t.metrics.get("sharpe", float("nan")) - v.metrics.get("sharpe", float("nan"))
    print()
    print(f"TWSQ       Sharpe {t.metrics.get('sharpe'):.2f}  maxDD {t.metrics.get('max_drawdown'):.1%}  orders {n_orders}  (exp #{t.experiment_id})")
    print(f"Vectorized Sharpe {v.metrics.get('sharpe'):.2f}  maxDD {v.metrics.get('max_drawdown'):.1%}  (exp #{v.experiment_id})")
    print(f"Gap {gap:+.2f}  -> {'OK' if abs(gap) <= 0.2 else 'INVESTIGATE: engines disagree by > 0.2'}")


if __name__ == "__main__":
    main()
