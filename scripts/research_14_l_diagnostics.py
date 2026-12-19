#!/usr/bin/env python3
"""Idea L (fade retail positioning, BTC perp): is the holdout result alpha or bear-market beta?

    python scripts/research_14_l_diagnostics.py

1. Beta / alpha: OLS of daily L net returns on BTC perp returns, dev and holdout separately,
   Newey-West (5 lags) t-stats; up/down-market betas; pnl split into static exposure
   (mean position x mean BTC return) and timing (covariance of position and return);
   long days vs short days. Extra: is L a disguised trend follower? (correlation of its position
   with BTC trend signals; alpha after adding a BTC trend book as a second factor.)
2. Parameter neighbourhood, dev only: z-window {30, 60, 90, 120, 180}, all else frozen.
3. DSR with N = ideas taken to the holdout.
4. Calibration for the paper kill rule: distribution of rolling 56-day stats over dev + holdout.
Uses only data already in the repo: no new holdout is touched.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trading.research.carry import CACHE  # noqa: E402
from trading.research.flow_ideas import SignalParams, run_signal_book  # noqa: E402
from trading.research.journal import Journal  # noqa: E402
from trading.research.metrics import expected_max_sharpe, probabilistic_sharpe, sharpe  # noqa: E402
from trading.research.perp_ideas import MajorsTrendParams, run_majors_trend  # noqa: E402

DEV = (pd.Timestamp("2023-06-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"))
HOLD = (pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-12-11", tz="UTC"))
FROZEN = SignalParams(kind="retail_fade", window=90, assets=("BTC/USDT",))
HOLDOUT_EXPS = {19: "trend A", 20: "trend B", 21: "trend C", 24: "carry v2", 27: "F funding L/S",
                34: "E2 equities", 42: "L positioning", 43: "M on-chain"}
WINDOW = 56  # 8 weeks of paper


def ols_nw(y: pd.Series, X: pd.DataFrame, lags: int = 5) -> pd.DataFrame:
    X = X.assign(const=1.0)[["const", *X.columns]]
    xv, yv = X.to_numpy(), y.to_numpy()
    xtx_inv = np.linalg.inv(xv.T @ xv)
    b = xtx_inv @ xv.T @ yv
    e = yv - xv @ b
    u = xv * e[:, None]
    s = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        s += (1 - k / (lags + 1)) * (g + g.T)
    se = np.sqrt(np.diag(xtx_inv @ s @ xtx_inv))
    r2 = 1 - e.var() / yv.var()
    out = pd.DataFrame({"coef": b, "t": b / se}, index=X.columns)
    out.attrs["r2"] = r2
    return out


def span(x, s):
    return x[(x.index >= s[0]) & (x.index < s[1])]


def main() -> None:
    perp = pd.read_pickle(CACHE)
    pc, fu = perp["perp_close"], perp["funding"]
    data = pd.read_pickle(ROOT / "data" / "flow" / "metrics.pkl")
    run = run_signal_book(pc, fu, data, FROZEN)
    net = run.net_ret
    pos = run.weights["BTC/USDT"].shift(1).fillna(0.0)  # position held during each day
    btc = pc["BTC/USDT"].pct_change(fill_method=None).reindex(net.index).fillna(0.0)
    trend = run_majors_trend(pc, fu, MajorsTrendParams(assets=("BTC/USDT",), lookbacks=(20, 60, 120))).net_ret
    px = pc["BTC/USDT"]
    tsig = {f"sign {lb}d BTC return": np.sign(px.pct_change(lb, fill_method=None)).shift(1).reindex(net.index)
            for lb in (20, 60, 120)}

    print("== 1. Beta / alpha, frozen config retail_fade_z90_BTC (net of costs and funding)")
    for name, s in (("dev", DEV), ("holdout", HOLD)):
        y, x, p = span(net, s), span(btc, s), span(pos, s)
        f = ols_nw(y, x.to_frame("btc"))
        a, b = f.loc["const"], f.loc["btc"]
        up, dn = x > 0, x < 0
        b_up = ols_nw(y[up], x[up].to_frame("btc")).loc["btc", "coef"]
        b_dn = ols_nw(y[dn], x[dn].to_frame("btc")).loc["btc", "coef"]
        gross = p * x
        n = len(p)
        static, timing = n * p.mean() * x.mean(), n * ((p - p.mean()) * (x - x.mean())).mean()
        lo, sh = p > 0.01, p < -0.01
        f2 = ols_nw(y, pd.DataFrame({"btc": x, "trend": span(trend, s)}))
        print(f"\n[{name}] {s[0].date()} → {(s[1] - pd.Timedelta(days=1)).date()}, {n} days; "
              f"L {(1 + y).prod() - 1:+.1%} Sharpe {sharpe(y, 365):.2f}; BTC perp {(1 + x).prod() - 1:+.1%}")
        print(f"  alpha {a['coef'] * 365:+.1%}/yr (t {a['t']:.2f}) | beta {b['coef']:+.3f} (t {b['t']:.2f}) | "
              f"R2 {f.attrs['r2']:.3f} | beta up-days {b_up:+.3f}, down-days {b_dn:+.3f}")
        print(f"  position: mean {p.mean():+.3f}, mean |pos| {p.abs().mean():.3f}; long {lo.mean():.0%}, "
              f"short {sh.mean():.0%}, flat {1 - lo.mean() - sh.mean():.0%} of days")
        print(f"  gross price pnl (sum) {gross.sum():+.1%} = static exposure {static:+.1%} + timing {timing:+.1%}")
        for lab, m in (("long days", lo), ("short days", sh)):
            print(f"  {lab:<10}: {m.sum():3d} days, L sum {y[m].sum():+.1%}, mean {y[m].mean() * 1e4:+.1f} bps/day, "
                  f"hit rate {(y[m] > 0).mean():.0%}; BTC on those days {x[m].mean() * 1e4:+.1f} bps/day")
        print(f"  with a BTC trend book as 2nd factor: alpha {f2.loc['const', 'coef'] * 365:+.1%}/yr "
              f"(t {f2.loc['const', 't']:.2f}), trend loading {f2.loc['trend', 'coef']:+.2f} (t {f2.loc['trend', 't']:.2f}); "
              f"corr(L, trend book) {y.corr(span(trend, s)):+.2f}")
        print("  corr(position, " + ", ".join(f"{k} {span(p, s).corr(span(v, s)):+.2f}" for k, v in tsig.items()) + ")")

    print("\n== 2. Neighbourhood on dev only (BTC, everything else frozen)")
    rows = []
    dev_pc, dev_fu = pc[pc.index < DEV[1]], fu[fu.index < DEV[1]]
    dev_data = {k: v[v.index < DEV[1]] for k, v in data.items()}
    for w in (30, 60, 90, 120, 180):
        for cost in (6.0, 12.0):
            p = SignalParams(kind="retail_fade", window=w, assets=("BTC/USDT",), cost_bps=cost)
            r = span(run_signal_book(dev_pc, dev_fu, dev_data, p).net_ret, DEV)
            rows.append({"window": w, "cost": cost, "sharpe": sharpe(r, 365), "ret": (1 + r).prod() - 1})
    nb = pd.DataFrame(rows).pivot(index="window", columns="cost", values=["sharpe", "ret"])
    nb.columns = ["Sharpe", "Sharpe 2x cost", "return", "return 2x cost"]
    print(nb.to_string(float_format=lambda v: f"{v:.2f}"))
    # by half of dev, to see if the plateau is stable in time
    mid = pd.Timestamp("2024-08-15", tz="UTC")
    halves = {}
    for w in (30, 60, 90, 120, 180):
        r = span(run_signal_book(dev_pc, dev_fu, dev_data,
                                 SignalParams(kind="retail_fade", window=w, assets=("BTC/USDT",))).net_ret, DEV)
        halves[w] = (sharpe(r[r.index < mid], 365), sharpe(r[r.index >= mid], 365))
    print("by half of dev (2023-06→2024-08 | 2024-08→2025-10): "
          + ", ".join(f"{w}: {a:.2f} | {b:.2f}" for w, (a, b) in halves.items()))

    print("\n== 3. DSR, N = ideas taken to the holdout")
    j = Journal()
    srs = {}
    for eid, lab in HOLDOUT_EXPS.items():
        m = j.experiment(eid)["metrics"]
        srs[lab] = m["sharpe"]
    srs = pd.Series(srs)
    print("holdout Sharpes: " + ", ".join(f"{k} {v:.2f}" for k, v in srs.items()))
    L = j.returns(42)["net_ret"]
    T = len(L)
    sr_d = L.mean() / L.std(ddof=1)
    skew, kurt = float(L.skew()), float(L.kurt() + 3)
    std_d = srs.std(ddof=1) / math.sqrt(365)
    for lab, n, sd in (("N=8, cross-idea Sharpe spread", 8, std_d),
                       ("N=7 crypto only, cross-idea spread", 7, srs.drop("E2 equities").std(ddof=1) / math.sqrt(365)),
                       ("N=8, textbook spread 1/sqrt(T)", 8, None)):
        bench = expected_max_sharpe(n, T, sd)
        dsr = probabilistic_sharpe(sr_d, T, skew, kurt, bench)
        print(f"  {lab:<38}: L holdout Sharpe {sr_d * math.sqrt(365):.2f} vs expected max of noise "
              f"{bench * math.sqrt(365):.2f} -> DSR {dsr:.3f}")
    print(f"  ({T} days, skew {skew:.2f}, kurtosis {kurt:.1f}; walk-forward stream #42)")

    print(f"\n== 4. Rolling {WINDOW}-day windows of the frozen config, dev + holdout (for the paper rule)")
    full = (net.index >= DEV[0]) & (net.index < HOLD[1])
    y, x = net[full], btc[full]
    stats = []
    for i in range(WINDOW, len(y) + 1, 7):
        yy, xx = y.iloc[i - WINDOW:i], x.iloc[i - WINDOW:i]
        beta = np.cov(yy, xx)[0, 1] / xx.var()
        stats.append({"ret": (1 + yy).prod() - 1, "alpha": (yy - beta * xx).mean() * 365, "beta": beta,
                      "sharpe": sharpe(yy, 365), "maxdd": ((1 + yy).cumprod() / (1 + yy).cumprod().cummax() - 1).min()})
    st = pd.DataFrame(stats)
    q = st.quantile([0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]).T
    print(q.to_string(float_format=lambda v: f"{v:+.3f}"))
    print(f"  share of windows with alpha <= 0: {(st['alpha'] <= 0).mean():.0%}; with return <= 0: "
          f"{(st['ret'] <= 0).mean():.0%}; |beta| > 0.5: {(st['beta'].abs() > 0.5).mean():.0%}; "
          f"beta < -0.5: {(st['beta'] < -0.5).mean():.0%}")
    print(f"  worst {WINDOW}-day drawdown {st['maxdd'].min():.1%}; Sharpe-2 strategy over {WINDOW} days: "
          f"P(Sharpe estimate < 0) ~ {0.5 * math.erfc(2 / math.sqrt(365 / WINDOW) / math.sqrt(2)):.0%}")


if __name__ == "__main__":
    main()
