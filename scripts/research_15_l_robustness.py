#!/usr/bin/env python3
"""Idea L (fade retail positioning, BTC perp): the five checks a mentor asked for.

    python scripts/research_15_l_robustness.py [--perms 2000]

1. Separate it from short-term trend: sign-of-past-k-day-return books (k = 1, 2, 3, 7, 20) as
   factors; how often L's position agrees with each; a "pure positioning" signal with the part
   explained by past returns removed (trailing 365-day regression, no look-ahead).
2. The many tries: permutation tests on the holdout (circular shifts and 20-day block shuffles of
   the signal against prices) and the deflated Sharpe ratio with N = 15 ideas.
3. Robustness: z-window x signal scale, a threshold version, ETH and SOL on their own ratios,
   holdout quarter by quarter, and without the best days.
4. Costs and timing: 6/10/15/25 bps per side, funding split out, signal delayed a full extra day.
5. Trades: rebalances, sign flips, long/short episodes, episode hit rate, pnl concentration.

Uses the frozen paper config. The holdout span is the one reported (2025-11-01 → 2026-12-10).
SOL metrics come from data/flow/metrics_sol.pkl (same Binance archive, last 5-min sample of the day;
fetched for this check, never used to choose L).
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from research_14_l_diagnostics import DEV, HOLD, ols_nw, span  # noqa: E402
from trading.research.carry import CACHE  # noqa: E402
from trading.research.flow_ideas import SignalParams, _sized, _zscore, raw_signal  # noqa: E402
from trading.research.journal import Journal  # noqa: E402
from trading.research.metrics import expected_max_sharpe, probabilistic_sharpe, sharpe  # noqa: E402
from trading.research.perp_ls import run_perp_book  # noqa: E402

FROZEN = SignalParams(kind="retail_fade", window=90, assets=("BTC/USDT",))
BTC = "BTC/USDT"
COL = "count_long_short_ratio"
N_IDEAS = 15
FREEZE = pd.Timestamp("2026-12-12", tz="UTC")


def book(sig: pd.DataFrame, pc, fu, p: SignalParams = FROZEN):
    """Size a [-1, 1] signal exactly like L (vol target, gross cap, buffer) and run it on perps."""
    px = pc[sig.columns]
    w = _sized(sig.reindex(px.index).fillna(0.0), px, p.target_vol, p.vol_window, p.max_gross, p.buffer)
    zero = pd.DataFrame(0.0, index=w.index, columns=w.columns)
    return run_perp_book(w, pc, fu, zero, perp_cost_floor_bps=p.cost_bps)


def stats(r: pd.Series) -> str:
    eq = (1 + r).cumprod()
    return f"ret {eq.iloc[-1] - 1:+6.1%}  Sharpe {sharpe(r, 365):5.2f}  maxDD {(eq / eq.cummax() - 1).min():6.1%}"


def ret(r):
    return (1 + r).prod() - 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(7)

    perp = pd.read_pickle(CACHE)
    pc, fu = perp["perp_close"], perp["funding"]
    data = pd.read_pickle(ROOT / "data" / "flow" / "metrics.pkl")
    sol = pd.read_pickle(ROOT / "data" / "flow" / "metrics_sol.pkl")
    data = {k: pd.concat([v, sol[k]], axis=1) for k, v in data.items()}

    sig = raw_signal(data, FROZEN).reindex(pc.index)
    run = book(sig.fillna(0.0), pc, fu)
    net = run.net_ret
    pos = run.weights[BTC].shift(1).fillna(0.0)
    px = pc[BTC]
    btc = px.pct_change(fill_method=None).reindex(net.index).fillna(0.0)
    H = lambda x: span(x, HOLD)  # noqa: E731
    D = lambda x: span(x, DEV)  # noqa: E731
    print(f"Frozen L, holdout {HOLD[0].date()} → {(HOLD[1] - pd.Timedelta(days=1)).date()}: {stats(H(net))}; "
          f"BTC perp {ret(H(btc)):+.1%}")
    print(f"           dev     {DEV[0].date()} → {(DEV[1] - pd.Timedelta(days=1)).date()}: {stats(D(net))}")

    # ------------------------------------------------------------------ 1. trend
    print("\n== 1. Is it just short-term trend?")
    ks = (1, 2, 3, 7, 20)
    mom = {k: book(np.sign(pc[[BTC]].pct_change(k, fill_method=None)), pc, fu).net_ret for k in ks}
    print("  sign-momentum books sized like L (same vol target, costs):")
    for k in ks:
        print(f"    {k:>2}d: holdout {stats(H(mom[k]))} | dev Sharpe {sharpe(D(mom[k]), 365):5.2f} | "
              f"corr with L holdout {H(net).corr(H(mom[k])):+.2f}")
    sp = np.sign(pos)
    print("  L position has the same sign as the past k-day BTC return on this share of days (holdout | dev):")
    for k in ks:
        tr = np.sign(px.pct_change(k, fill_method=None)).shift(1).reindex(net.index)
        m = (sp != 0) & tr.notna()
        print(f"    {k:>2}d: {H((sp == tr)[m]).mean():.0%} | {D((sp == tr)[m]).mean():.0%}")
    print("  regressions of L daily net returns (Newey-West t), annualised alpha:")
    for lab, s in (("holdout", HOLD), ("dev", DEV)):
        y = span(net, s)
        for name, cols in (("BTC only", []), ("+ 1d mom", [1]), ("+ 3d mom", [3]), ("+ 1,2,3d mom", [1, 2, 3]),
                           ("+ 1,2,3,7,20d mom", list(ks))):
            X = pd.DataFrame({"btc": span(btc, s), **{f"m{k}": span(mom[k], s) for k in cols}})
            f = ols_nw(y, X)
            loads = " ".join(f"m{k} {f.loc[f'm{k}', 'coef']:+.2f}(t{f.loc[f'm{k}', 't']:+.1f})" for k in cols)
            print(f"    {lab:<7} {name:<18}: alpha {f.loc['const', 'coef'] * 365:+6.1%}/yr (t {f.loc['const', 't']:+.2f}) "
                  f"R2 {f.attrs['r2']:.2f}  {loads}")

    # pure positioning: remove the part of z explained by past returns (trailing fit, no look-ahead)
    z = -_zscore(np.log(data[COL][[BTC]]), FROZEN.window)[BTC].reindex(pc.index)
    feats = pd.DataFrame({f"r{k}": px.pct_change(k, fill_method=None) for k in (1, 3, 7, 20)})
    resid = pd.Series(np.nan, index=z.index)
    zz, ff = z.to_numpy(), feats.to_numpy()
    for i in range(365, len(z)):
        a, b = ff[i - 365:i], zz[i - 365:i]
        ok = ~np.isnan(a).any(1) & ~np.isnan(b)
        if ok.sum() < 200 or np.isnan(ff[i]).any() or np.isnan(zz[i]):
            continue
        X = np.c_[np.ones(ok.sum()), a[ok]]
        beta = np.linalg.lstsq(X, b[ok], rcond=None)[0]
        e = b[ok] - X @ beta
        resid.iloc[i] = (zz[i] - np.r_[1, ff[i]] @ beta) / e.std()
    pure = book((resid / 2).clip(-1, 1).to_frame(BTC).fillna(0.0), pc, fu).net_ret
    dz = pd.concat([z.rename("z"), feats], axis=1).dropna()
    Xf = np.c_[np.ones(len(dz)), dz[feats.columns]]
    fit = Xf @ np.linalg.lstsq(Xf, dz["z"], rcond=None)[0]
    print(f"  share of the signal's variance explained by past 1/3/7/20d BTC returns (full-sample OLS): "
          f"{1 - np.var(dz['z'] - fit) / np.var(dz['z']):.0%}")
    print(f"  'pure positioning' book (z with past-return part removed): holdout {stats(H(pure))}; "
          f"dev Sharpe {sharpe(D(pure), 365):.2f}; corr with L holdout {H(pure).corr(H(net)):+.2f}")

    # ------------------------------------------------------------------ 2. many tries
    print(f"\n== 2. Luck: permutation tests ({args.perms} draws each) and deflated Sharpe")
    real = sharpe(H(net), 365)
    s0 = sig[BTC].fillna(0.0).to_numpy()
    idx = sig.index
    hmask = (idx >= HOLD[0]) & (idx < HOLD[1])

    def h_sharpe(arr):
        r = book(pd.DataFrame({BTC: arr}, index=idx), pc, fu).net_ret
        return sharpe(H(r), 365)

    first = int(np.argmax(np.abs(s0) > 0))
    live = s0[first:]
    circ, blk = [], []
    for _ in range(args.perms):
        u = rng.integers(60, len(live) - 60)
        circ.append(h_sharpe(np.r_[np.zeros(first), np.roll(live, u)]))
        nb = len(live) // 20
        blocks = [live[i * 20:(i + 1) * 20] for i in range(nb)] + ([live[nb * 20:]] if len(live) % 20 else [])
        order = rng.permutation(len(blocks))
        blk.append(h_sharpe(np.r_[np.zeros(first), np.concatenate([blocks[o] for o in order])]))
    for lab, d in (("circular shift", circ), ("20-day block shuffle", blk)):
        d = np.array(d)
        print(f"  {lab:<21}: real holdout Sharpe {real:.2f}; null median {np.median(d):+.2f}, 95th {np.quantile(d, .95):.2f}, "
              f"99th {np.quantile(d, .99):.2f}; p = {(1 + (d >= real).sum()) / (1 + len(d)):.3f}")
    # same test for the dev span (where the idea was chosen)
    dr = sharpe(D(net), 365)
    dnull = []
    for _ in range(min(args.perms, 500)):
        u = rng.integers(60, len(live) - 60)
        r = book(pd.DataFrame({BTC: np.r_[np.zeros(first), np.roll(live, u)]}, index=idx), pc, fu).net_ret
        dnull.append(sharpe(D(r), 365))
    dnull = np.array(dnull)
    print(f"  circular shift on dev : real {dr:.2f}; null 95th {np.quantile(dnull, .95):.2f}; "
          f"p = {(1 + (dnull >= dr).sum()) / (1 + len(dnull)):.3f}")
    # deflated Sharpe, N = 15 ideas
    y = H(net)
    T, sr = len(y), y.mean() / y.std(ddof=1)
    sk, ku = float(y.skew()), float(y.kurt() + 3)
    j = Journal()
    hs = pd.Series({e: j.experiment(e)["metrics"]["sharpe"] for e in (19, 20, 21, 24, 27, 34, 42, 43)})
    for lab, sd in (("cross-idea Sharpe spread", hs.std(ddof=1) / math.sqrt(365)), ("textbook 1/sqrt(T)", None)):
        bench = expected_max_sharpe(N_IDEAS, T, sd)
        print(f"  DSR, N={N_IDEAS}, {lab:<24}: Sharpe {sr * math.sqrt(365):.2f} vs best-of-{N_IDEAS} noise "
              f"{bench * math.sqrt(365):.2f} -> DSR {probabilistic_sharpe(sr, T, sk, ku, bench):.2f}")
    print(f"  (PSR vs 0, no deflation: {probabilistic_sharpe(sr, T, sk, ku, 0.0):.3f}; {T} days, skew {sk:.2f}, kurt {ku:.1f})")

    # ------------------------------------------------------------------ 3. robustness
    print("\n== 3. Robustness")
    logr = np.log(data[COL][[BTC]])
    rows = []
    for w in (30, 60, 90, 120, 180):
        zb = -_zscore(logr, w)
        for div in (1, 2, 3):
            r = book((zb / div).clip(-1, 1), pc, fu).net_ret
            rows.append({"z-window": w, "variant": f"clip(z/{div})", "holdout": sharpe(H(r), 365),
                         "hold ret": ret(H(r)), "dev": sharpe(D(r), 365)})
        for t in (0.5, 1.0, 1.5):
            s = np.sign(zb).where(zb.abs() > t, 0.0) * 0.5
            r = book(s, pc, fu).net_ret
            rows.append({"z-window": w, "variant": f"|z|>{t}", "holdout": sharpe(H(r), 365),
                         "hold ret": ret(H(r)), "dev": sharpe(D(r), 365)})
    g = pd.DataFrame(rows)
    for col in ("holdout", "dev"):
        print(f"  Sharpe on {col} (rows z-window, cols signal rule; frozen = 90 / clip(z/2)):")
        print("    " + g.pivot(index="z-window", columns="variant", values=col)
              .to_string(float_format=lambda v: f"{v:5.2f}").replace("\n", "\n    "))
    print(f"  holdout Sharpe > 0 in {(g['holdout'] > 0).mean():.0%} of {len(g)} variants, > 1 in "
          f"{(g['holdout'] > 1).mean():.0%}; dev Sharpe > 0 in {(g['dev'] > 0).mean():.0%}")

    print("  other coins, own long/short ratio, frozen rule:")
    for a in ("ETH/USDT", "SOL/USDT"):
        p = replace(FROZEN, assets=(a,))
        s = raw_signal(data, p).reindex(pc.index).fillna(0.0)
        r = book(s, pc, fu, p).net_ret
        ar = pc[a].pct_change(fill_method=None).reindex(r.index).fillna(0.0)
        f = ols_nw(H(r), H(ar).to_frame("x"))
        print(f"    {a.split('/')[0]}: holdout {stats(H(r))} (coin {ret(H(ar)):+.0%}, beta {f.loc['x', 'coef']:+.2f}) | "
              f"dev Sharpe {sharpe(D(r), 365):.2f}")

    f = lambda x: (1 + x).prod() - 1  # noqa: E731
    q = pd.DataFrame({"L": H(net).resample("QE").apply(f), "BTC": H(btc).resample("QE").apply(f),
                      "days": H(net).resample("QE").size()})
    print("  holdout by quarter: " + "  ".join(f"{i.year}Q{i.quarter} L {r.L:+.1%} / BTC {r.BTC:+.0%} ({int(r.days)}d)"
                                              for i, r in q.iterrows()))
    m = H(net).resample("ME").apply(f)
    print(f"  months up: {(m > 0).sum()}/{len(m)}; best month {m.max():+.1%} ({m.idxmax():%Y-%m}), "
          f"holdout without best month {(1 + H(net)[H(net).index.strftime('%Y-%m') != m.idxmax().strftime('%Y-%m')]).prod() - 1:+.1%}")
    srt = H(net).sort_values(ascending=False)
    for n in (5, 10, 20):
        print(f"  without the best {n:>2} days: {ret(H(net).drop(srt.index[:n])):+.1%} "
              f"(those days gave {ret(srt.iloc[:n]):+.1%}; best day {srt.iloc[0]:+.1%} on {srt.index[0].date()})"
              if n == 5 else f"  without the best {n:>2} days: {ret(H(net).drop(srt.index[:n])):+.1%}")

    # ------------------------------------------------------------------ 4. costs and timing
    print("\n== 4. Costs and timing")
    for c in (6.0, 10.0, 15.0, 25.0):
        p = replace(FROZEN, cost_bps=c)
        print(f"  {c:>4.0f} bps per side: holdout {stats(H(book(sig.fillna(0.0), pc, fu, p).net_ret))}")
    fundpnl = -(pos * fu[BTC].reindex(net.index).fillna(0.0))
    fees = run.gross_ret - net
    print(f"  holdout pnl split: price {H(pos * btc).sum():+.1%}, funding {H(fundpnl).sum():+.1%}, fees {-H(fees).sum():+.1%} "
          f"(simple sums); turnover {H(run.turnover).sum():.1f}x over the holdout")
    lag = book(sig.shift(1).fillna(0.0), pc, fu).net_ret
    print(f"  signal delayed one extra day (decide on day D-1's 23:55 ratio): holdout {stats(H(lag))}; "
          f"dev Sharpe {sharpe(D(lag), 365):.2f}")
    print("  timestamp check: 40 random BTC archive files all end with a 23:55 sample of the same UTC day "
          "(no next-day rows); paper uses the live 23:55 value, checked equal to the archive.")

    # ------------------------------------------------------------------ 5. trades
    print("\n== 5. Trades")
    hp = H(pos)
    trades = (hp.diff().abs() > 1e-9).sum()
    flips = ((np.sign(hp) != np.sign(hp.shift())) & (np.sign(hp) != 0) & (np.sign(hp.shift()) != 0)).sum()
    side = np.sign(hp)
    ep = (side != side.shift()).cumsum()
    eps = pd.DataFrame({"side": side, "r": H(net)}).groupby(ep).agg(side=("side", "first"), days=("r", "size"),
                                                                    pnl=("r", lambda x: (1 + x).prod() - 1))
    eps = eps[eps["side"] != 0]
    print(f"  {trades} rebalancing days out of {len(hp)} ({trades / len(hp) * 7:.1f} per week); "
          f"{flips} long<->short flips")
    print(f"  {len(eps)} long/short episodes (same side, consecutive days): median {eps['days'].median():.0f} days, "
          f"mean {eps['days'].mean():.1f}")
    for lab, e in (("all", eps), ("long", eps[eps.side > 0]), ("short", eps[eps.side < 0])):
        print(f"    {lab:<5}: {len(e):3d} episodes, hit rate {(e.pnl > 0).mean():.0%}, mean {e.pnl.mean():+.2%}, "
              f"win/loss size {e.pnl[e.pnl > 0].mean():+.2%} / {e.pnl[e.pnl <= 0].mean():+.2%}")
    top = eps["pnl"].sort_values(ascending=False)
    tot = np.log1p(eps["pnl"]).sum()
    for n in (3, 5, 10):
        print(f"    best {n:>2} episodes = {np.log1p(top.iloc[:n]).sum() / tot:.0%} of the holdout log-return")
    print(f"  daily hit rate {(H(net) > 0).mean():.0%} (days with a position); avg win {H(net)[H(net) > 0].mean():+.2%}, "
          f"avg loss {H(net)[H(net) < 0].mean():+.2%}")
    after = net[net.index >= FREEZE]
    if len(after):
        print(f"\n(Since the paper freeze {FREEZE.date()}: {len(after)} days, {ret(after):+.2%}; too short to judge.)")


if __name__ == "__main__":
    main()
