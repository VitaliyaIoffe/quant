#!/usr/bin/env python3
"""Does Binance retail positioning improve a plain BTC trend strategy, after costs and at equal risk?

    python scripts/research_16_l_addon.py audit         # task 1: reproduce headline numbers, check the engine
    python scripts/research_16_l_addon.py preregister   # write the pre-registration to the journal (once)

Tasks 2-6 (equal-risk comparison, add-on test, max-statistic permutation, basket, paper tracking) are added
only after the pre-registration in docs/PREREG_L_ADDON.md has been approved. L itself, its paper run and its
kill rule are not touched by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from trading.research.carry import CACHE  # noqa: E402
from trading.research.flow_ideas import SignalParams, raw_signal, run_signal_book  # noqa: E402
from trading.research.journal import Journal  # noqa: E402
from trading.research.metrics import sharpe  # noqa: E402

DEV = (pd.Timestamp("2023-06-01", tz="UTC"), pd.Timestamp("2025-11-01", tz="UTC"))
HOLD = (pd.Timestamp("2025-11-01", tz="UTC"), pd.Timestamp("2026-12-11", tz="UTC"))
FREEZE_L = pd.Timestamp("2026-12-12", tz="UTC")
FROZEN = SignalParams(kind="retail_fade", window=90, assets=("BTC/USDT",))
BTC, COL = "BTC/USDT", "count_long_short_ratio"
PREREG = ROOT / "docs" / "PREREG_L_ADDON.md"
IDEA_TITLE = "L add-on: retail-positioning residual on top of BTC 20-day trend"

# Headline numbers as reported (research_15 / L_robustness_checks), checked by `audit`.
CLAIMS = {
    "L holdout return": (0.536, "pct1"), "L holdout Sharpe": (2.20, "f2"), "L holdout maxDD": (-0.083, "pct1"),
    "agreement with 20d sign, holdout": (0.80, "pct0"), "R2 on momentum books, holdout": (0.77, "f2"),
    "20d momentum holdout return": (0.854, "pct1"), "20d momentum holdout Sharpe": (2.04, "f2"),
    "alpha after momentum, holdout": (0.17, "pct0"), "alpha t, holdout": (2.28, "f2"),
    "alpha after momentum, dev": (0.15, "pct0"), "alpha t, dev": (2.65, "f2"),
    "residual signal Sharpe, dev": (0.98, "f2"), "residual signal Sharpe, holdout": (0.30, "f2"),
    "DSR N=15, cross-idea spread": (0.33, "f2"), "DSR N=15, textbook": (0.73, "f2"),
    "episodes, holdout": (54, "int"), "top-3 episode share of log-return": (0.99, "pct0"),
}


def span(x, s):
    return x[(x.index >= s[0]) & (x.index < s[1])]


def load():
    perp = pd.read_pickle(CACHE)
    return perp["perp_close"], perp["funding"], pd.read_pickle(ROOT / "data" / "flow" / "metrics.pkl")


# --------------------------------------------------------------------------- task 1
def independent_L(pc: pd.DataFrame, fu: pd.DataFrame, ratio: pd.Series, cost_bps: float = 6.0) -> pd.DataFrame:
    """L rebuilt from the raw files with explicit loops, sharing no code with the research engine.

    Decision at the close of bar D (Binance daily bar D closes at D+1 00:00 UTC) uses the ratio sampled at
    D 23:55 and returns up to bar D. The position is held over bar D+1, which earns bar D+1's close-to-close
    return and pays the funding prints in (D+1 00:00, D+2 00:00]: a long pays positive funding.
    Costs: cost_bps x |change in position|, charged on the bar the new position is first held.
    """
    idx = pc.index
    px = pc[BTC].to_numpy()
    fund = fu[BTC].reindex(idx).fillna(0.0).to_numpy()
    lr = np.log(ratio.dropna())
    lv, n = lr.to_numpy(), len(lr)
    z = np.full(n, np.nan)
    for i in range(n):                       # 90-observation window ending at i, at least 45 observations
        w = lv[max(0, i - 89): i + 1]
        if len(w) >= 45:
            sd = w.std(ddof=1)
            z[i] = (lv[i] - w.mean()) / sd if sd > 0 else np.nan
    sig = pd.Series(np.clip(-z / 2, -1, 1), index=lr.index).reindex(idx).fillna(0.0).to_numpy()
    ret = np.r_[np.nan, px[1:] / px[:-1] - 1]
    target = np.zeros(len(idx))
    for i in range(len(idx)):                # 30-day realised vol of returns known at the close of bar i
        w = ret[max(0, i - 29): i + 1]
        w = w[~np.isnan(w)]
        if len(w) >= 15 and w.std(ddof=1) > 0:
            t = sig[i] * 0.25 / (w.std(ddof=1) * math.sqrt(365))
            target[i] = float(np.clip(t, -1.0, 1.0))
    held = np.zeros(len(idx))                # 5% no-trade buffer, always allowed to go flat
    prev = 0.0
    for i in range(len(idx)):
        t = target[i]
        if abs(t - prev) >= 0.05 or (t == 0 and prev != 0):
            prev = t
        held[i] = prev
    pos = np.r_[0.0, held[:-1]]              # decided at close of bar i-1, held over bar i
    r = np.nan_to_num(ret)
    gross = pos * (r - fund)
    cost = np.abs(np.diff(np.r_[0.0, pos])) * cost_bps * 1e-4
    return pd.DataFrame({"net": gross - cost, "pos": pos, "price": pos * r, "funding": -pos * fund, "cost": -cost},
                        index=idx)


def lookahead_probe(pc, fu, data, n_dates: int = 25, seed: int = 3) -> tuple[int, float]:
    """Truncate every input at a random date D, rerun L, compare the decision for D with the full run's."""
    full = run_signal_book(pc, fu, data, FROZEN).weights[BTC]
    rng = np.random.default_rng(seed)
    days = full.index[(full.index >= DEV[0]) & (full.index < HOLD[1])]
    worst = 0.0
    for d in rng.choice(days, n_dates, replace=False):
        cut = {k: v[v.index <= d] for k, v in data.items()}
        w = run_signal_book(pc[pc.index <= d], fu[fu.index <= d], cut, FROZEN).weights[BTC]
        worst = max(worst, abs(w.loc[d] - full.loc[d]))
    return n_dates, worst


def research15_numbers() -> dict[str, float]:
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "research_15_l_robustness.py"), "--perms", "200"],
                         capture_output=True, text=True, check=True).stdout
    g = lambda pat, k=1: float(re.search(pat, out, re.S).group(k))  # noqa: E731
    hold = re.search(r"holdout \+ 1,2,3,7,20d mom : alpha ([+-][\d.]+)%/yr \(t ([+-][\d.]+)\) R2 ([\d.]+)", out)
    dev = re.search(r"dev     \+ 1,2,3,7,20d mom : alpha ([+-][\d.]+)%/yr \(t ([+-][\d.]+)\)", out)
    return {
        "L holdout return": g(r"Frozen L, holdout .*?ret\s+([+-][\d.]+)%") / 100,
        "L holdout Sharpe": g(r"Frozen L, holdout .*?Sharpe\s+([\d.]+)"),
        "L holdout maxDD": g(r"Frozen L, holdout .*?maxDD\s+([+-][\d.]+)%") / 100,
        "agreement with 20d sign, holdout": g(r"\n\s+20d: (\d+)% \|") / 100,
        "R2 on momentum books, holdout": float(hold.group(3)),
        "20d momentum holdout return": g(r"20d: holdout ret\s+([+-][\d.]+)%") / 100,
        "20d momentum holdout Sharpe": g(r"20d: holdout ret.*?Sharpe\s+([\d.]+)"),
        "alpha after momentum, holdout": float(hold.group(1)) / 100, "alpha t, holdout": float(hold.group(2)),
        "alpha after momentum, dev": float(dev.group(1)) / 100, "alpha t, dev": float(dev.group(2)),
        "residual signal Sharpe, dev": g(r"'pure positioning'.*?dev Sharpe ([\d.]+)"),
        "residual signal Sharpe, holdout": g(r"'pure positioning'.*?holdout ret.*?Sharpe\s+([\d.]+)"),
        "DSR N=15, cross-idea spread": g(r"cross-idea Sharpe spread.*?DSR ([\d.]+)"),
        "DSR N=15, textbook": g(r"textbook 1/sqrt\(T\).*?DSR ([\d.]+)"),
        "episodes, holdout": g(r"(\d+) long/short episodes"),
        "top-3 episode share of log-return": g(r"best\s+3 episodes = (\d+)%") / 100,
    }


def fmt(v, kind):
    return {"pct1": f"{v:+.1%}", "pct0": f"{v:+.0%}", "f2": f"{v:.2f}", "int": f"{v:.0f}"}[kind]


def close_enough(got, want, kind):
    tol = {"pct1": 0.0005, "pct0": 0.005, "f2": 0.005, "int": 0.5}[kind]
    return abs(got - want) <= tol + 1e-12


def audit() -> bool:
    pc, fu, data = load()
    ok_all = True
    print("== 1a. Headline numbers (rerun of research_15 on the current data files)")
    got = research15_numbers()
    for k, (want, kind) in CLAIMS.items():
        ok = close_enough(got[k], want, kind)
        ok_all &= ok
        print(f"  {'OK ' if ok else 'XX '} {k:<36} claimed {fmt(want, kind):>7}  reproduced {fmt(got[k], kind):>7}")

    print("\n== 1b. Independent rebuild of L (explicit loops, no shared engine code)")
    eng = run_signal_book(pc, fu, data, FROZEN)
    ind = independent_L(pc, fu, data[COL][BTC])
    both = pd.concat({"engine": eng.net_ret, "indep": ind["net"]}, axis=1).dropna()
    sl = span(both, (DEV[0], HOLD[1]))
    diff = (sl["engine"] - sl["indep"]).abs().max()
    ok = diff < 1e-10
    ok_all &= ok
    print(f"  {'OK ' if ok else 'XX '} max |daily return difference| dev+holdout = {diff:.2e}")
    h = span(ind, HOLD)
    print(f"      independent holdout: return {(1 + h['net']).prod() - 1:+.1%}, Sharpe {sharpe(h['net'], 365):.2f}; "
          f"P&L parts (simple sums) price {h['price'].sum():+.1%}, funding {h['funding'].sum():+.1%}, "
          f"costs {h['cost'].sum():+.1%}")

    print("\n== 1c. Timing")
    n, worst = lookahead_probe(pc, fu, data)
    ok = worst < 1e-12
    ok_all &= ok
    print(f"  {'OK ' if ok else 'XX '} truncation test: inputs cut at {n} random dates, decision on that date "
          f"unchanged (max diff {worst:.1e}) -> no look-ahead in signal or sizing")
    w, pos = eng.weights[BTC], eng.weights[BTC].shift(1).fillna(0.0)
    r = pc[BTC].pct_change(fill_method=None).reindex(w.index).fillna(0.0)
    same_bar = span((w * r), (DEV[0], HOLD[1]))
    lagged = span((pos * r), (DEV[0], HOLD[1]))
    print(f"  OK  position lag: the engine earns weight(D-1) x return(D); for contrast, weight(D) x return(D) "
          f"would give Sharpe {sharpe(same_bar, 365):.2f} vs {sharpe(lagged, 365):.2f} lagged (price only)")
    print("  OK  bar convention: ccxt daily candles are stamped with their open time, so bar D closes at "
          "D+1 00:00 UTC; the ratio for D is the 23:55 sample of D (40/40 archive files checked earlier)")
    print("  !!  execution gap: the backtest fills at the 00:00 close using a 23:55 reading; the paper job "
          "runs at 00:20 UTC, so live fills are ~20 min later than modelled (a one-day delay costs "
          "Sharpe 2.20 -> 2.00 on the holdout, an upper bound)")

    print("\n== 1d. Funding sign and alignment")
    f = fu[BTC].reindex(w.index).fillna(0.0)
    fh = span(f, HOLD)
    print(f"  OK  funding is charged as position x (return - funding): longs pay when funding > 0. BTC funding "
          f"averaged {fh.mean() * 365:+.1%}/yr in the holdout ({(fh > 0).mean():.0%} of days positive)")
    print("  OK  daily_funding() puts prints in (D 00:00, D+1 00:00] into bar D: the same window as bar D's "
          "close-to-close return, so the held position pays exactly the prints during its holding bar")
    long_only = pd.Series(0.5, index=w.index)
    lo = (long_only.shift(1).fillna(0.0) * (r - f))
    print(f"      check: a constant 50% long, holdout, price {span(0.5 * r, HOLD).sum():+.1%} "
          f"funding {span(lo - 0.5 * r, HOLD).sum():+.2%} (negative = paid, as expected with positive funding)")

    print("\n== 1e. Costs")
    fees = span(eng.gross_ret - eng.net_ret, (DEV[0], HOLD[1]))
    turn = span(eng.turnover, (DEV[0], HOLD[1]))
    bps = fees.sum() / turn.sum() / 1e-4
    ok = abs(bps - 6.0) < 1e-9
    ok_all &= ok
    print(f"  {'OK ' if ok else 'XX '} fees / turnover = {bps:.4f} bps per unit traded (expected 6). A flip from "
          f"+w to -w pays on 2w. No spread, impact or borrow beyond that; funding is actual Binance prints.")

    print("\n== 1f. Paper ledger vs backtest (days after the freeze)")
    led_p = ROOT / "data" / "paper" / "positioning_decisions.csv"
    if led_p.exists():
        led = pd.read_csv(led_p)
        led["date"] = pd.to_datetime(led["date"], utc=True)
        led = led.set_index("date")["weight"]
        live = pd.read_csv(ROOT / "data" / "paper" / "btc_long_short_ratio.csv")
        live = pd.Series(live["value"].to_numpy(), index=pd.to_datetime(live["date"], utc=True))
        ratio = pd.concat([data[COL][BTC], live[~live.index.isin(data[COL].index)]]).sort_index()
        bt = run_signal_book(pc, fu, {COL: ratio.to_frame(BTC)}, FROZEN).weights[BTC].reindex(led.index)
        d = (bt - led).abs()
        print(f"  {'OK ' if d.max() < 1e-9 else '!! '} {len(led)} paper decisions "
              f"({led.index[0].date()} → {led.index[-1].date()}); max |backtest weight - ledger weight| = {d.max():.2e}")
    else:
        print("  -- no paper ledger found")

    print("\n== 1g. Trial accounting")
    j = Journal()
    ideas, ex = j.ideas(), j.experiments()
    crypto = ideas[~ideas["title"].str.startswith(("Equities", "Ensemble", "Benchmark"))]
    print(f"  journal: {len(ideas)} ideas ({len(crypto)} crypto, excluding equities/ensemble/benchmark), "
          f"{len(ex)} logged experiments; L's own grid was {int(ex.loc[ex['name'] == 'L_holdout_8grid', 'n_trials'].iloc[0])} configs")
    print("  !!  the '15 tries' used for the DSR is lower than the journal count; research_14/15 diagnostics "
          "were not logged as experiments. The pre-registration fixes the count used from here on.")
    print(f"\nAUDIT {'PASSED' if ok_all else 'FAILED'}: "
          + ("all reproduced, engine matches an independent rebuild." if ok_all else "see XX lines."))
    return ok_all


# --------------------------------------------------------------------------- pre-registration
def preregister() -> None:
    text = PREREG.read_text()
    digest = hashlib.sha256(text.encode()).hexdigest()
    j = Journal()
    if j.idea_id(IDEA_TITLE) is not None:
        print(f"already registered as idea #{j.idea_id(IDEA_TITLE)}; not rewriting (sha256 of the file now: {digest[:16]})")
        return
    hyp = ("At equal risk and after costs (6 bps per side + actual funding), adding the part of the Binance "
           "all-account long/short z-score that past BTC returns do not explain to a 20-day BTC trend book "
           "raises mean daily net return: book B (0.75 trend + 0.25 residual) beats A (trend alone).")
    iid = j.add_idea(IDEA_TITLE, hyp, status="idea", tags="positioning,trend,btc,perps,add-on,preregistered",
                     rationale=f"Pre-registration {PREREG.relative_to(ROOT)} sha256 {digest}. "
                               "Residual signal's dev/holdout Sharpe (0.98/0.30) was seen before registering.")
    j.update_idea(iid, notes=text)
    print(f"registered idea #{iid}: '{IDEA_TITLE}'\n  file {PREREG.relative_to(ROOT)}, sha256 {digest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["audit", "preregister"])
    a = ap.parse_args()
    if a.task == "audit":
        sys.exit(0 if audit() else 1)
    preregister()


if __name__ == "__main__":
    main()
