"""Strategy scorecard and promotion gates.

One function, :func:`scorecard`, turns a net-return series into every number
we use to judge a strategy. :func:`evaluate_gates` turns a scorecard into
pass/fail checks. Both are used by the research journal and the UI, so every
experiment is graded the same way.

Conventions
-----------
* Returns are simple per-period returns, net of costs unless named gross.
* Sharpe is arithmetic: mean / std * sqrt(periods_per_year), rf = 0.
* ``n_trials`` is how many configurations were tried for this idea, counting
  the failed ones. It feeds the Deflated Sharpe Ratio, which penalises
  picking the best of many backtests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

_N = NormalDist()
EULER_GAMMA = 0.5772156649015329

# Target from the brief: net OOS Sharpe >= 0.5.
TARGET_SHARPE = 0.5


@dataclass(frozen=True)
class GateSpec:
    key: str
    label: str
    metric: str
    op: str  # ">=" or "<=" or "abs<="
    threshold: float
    hard: bool = True  # soft gates are shown but do not block promotion


GATES: tuple[GateSpec, ...] = (
    GateSpec("sharpe", f"Net Sharpe >= {TARGET_SHARPE}", "sharpe", ">=", TARGET_SHARPE),
    GateSpec("sharpe_2x_cost", "Sharpe at 2x costs >= 0.25", "sharpe_2x_cost", ">=", 0.25),
    GateSpec("dsr", "Deflated Sharpe prob >= 0.90", "dsr", ">=", 0.90),
    GateSpec("max_dd", "Max drawdown >= -35%", "max_drawdown", ">=", -0.35),
    GateSpec("pos_years", "Positive Sharpe in >= 60% of years", "frac_positive_years", ">=", 0.60),
    GateSpec("n_obs", "At least 2 years of data", "years", ">=", 2.0),
    GateSpec("beta", "|Beta to benchmark| <= 0.6", "beta", "abs<=", 0.6, hard=False),
    GateSpec("alpha_t", "Alpha t-stat vs benchmark >= 1.0 (not just beta)", "alpha_tstat", ">=", 1.0, hard=False),
    GateSpec("turnover", "Annual turnover <= 25x", "annual_turnover", "<=", 25.0, hard=False),
)


def sharpe(returns: pd.Series, periods_per_year: float) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    sd = float(r.std(ddof=1))
    if sd < 1e-15:
        return float("nan")
    return float(r.mean() / sd * math.sqrt(periods_per_year))


def probabilistic_sharpe(
    sr_per_period: float, n_obs: int, skew: float, kurt: float, sr_benchmark: float = 0.0
) -> float:
    """P(true Sharpe > benchmark) given sample length and non-normal returns.

    Bailey & Lopez de Prado (2012). All Sharpes are per period, ``kurt`` is
    raw (normal = 3), not excess.
    """
    if n_obs < 3 or not np.isfinite(sr_per_period):
        return float("nan")
    denom = 1.0 - skew * sr_per_period + (kurt - 1.0) / 4.0 * sr_per_period**2
    if denom <= 0:
        return float("nan")
    z = (sr_per_period - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return float(_N.cdf(z))


def expected_max_sharpe(n_trials: int, n_obs: int, trial_sr_std: float | None = None) -> float:
    """Per-period Sharpe you'd expect from the best of ``n_trials`` zero-skill
    strategies (Bailey & Lopez de Prado 2014).

    ``trial_sr_std`` is the per-period standard deviation of Sharpe across the
    trials, measured on the same sample. Pass it when you have it: near-duplicate
    configs (e.g. a parameter grid) have a small spread, so they are penalised
    less than independent ideas. Without it, 1/sqrt(n_obs) is used, which
    treats every trial as independent (the harshest case)."""
    if n_trials <= 1:
        return 0.0
    sd = trial_sr_std if trial_sr_std is not None and trial_sr_std > 0 else math.sqrt(1.0 / max(n_obs, 2))
    a = _N.inv_cdf(1.0 - 1.0 / n_trials)
    b = _N.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return sd * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b)


def _max_drawdown(returns: pd.Series) -> float:
    eq = (1.0 + returns.fillna(0.0)).cumprod()
    return float((eq / eq.cummax() - 1.0).min())


def scorecard(
    net_ret: pd.Series,
    *,
    periods_per_year: float,
    gross_ret: pd.Series | None = None,
    turnover: pd.Series | None = None,
    benchmark_ret: pd.Series | None = None,
    n_trials: int = 1,
    trial_sharpe_std: float | None = None,
) -> dict[str, float]:
    """Every metric used to judge a strategy, as a flat dict of floats.

    ``trial_sharpe_std`` is the annualised spread of Sharpe across the trials
    behind this result, on the same sample; see :func:`expected_max_sharpe`.

    ``turnover`` is sum(|delta weight|) per period, so cost per period is
    turnover * cost_rate. If ``gross_ret`` and ``turnover`` are both given,
    ``sharpe_2x_cost`` re-prices the strategy with costs doubled.
    """
    r = pd.Series(net_ret).dropna().astype(float)
    n = len(r)
    out: dict[str, float] = {"n_obs": float(n), "years": n / periods_per_year}
    if n < 3:
        return out

    total = float((1.0 + r).prod() - 1.0)
    years = n / periods_per_year
    out["total_return"] = total
    out["cagr"] = (1.0 + total) ** (1.0 / years) - 1.0 if total > -1 else -1.0
    out["ann_vol"] = float(r.std(ddof=1) * math.sqrt(periods_per_year))
    out["sharpe"] = sharpe(r, periods_per_year)

    downside = r[r < 0]
    dd_sd = float(np.sqrt((downside**2).sum() / n)) if len(downside) else float("nan")
    out["sortino"] = (
        float(r.mean() / dd_sd * math.sqrt(periods_per_year)) if dd_sd and dd_sd > 0 else float("nan")
    )
    out["max_drawdown"] = _max_drawdown(r)
    out["calmar"] = out["cagr"] / abs(out["max_drawdown"]) if out["max_drawdown"] < 0 else float("nan")

    skew = float(r.skew())
    kurt = float(r.kurt()) + 3.0  # pandas gives excess kurtosis
    out["skew"] = skew
    out["kurtosis"] = kurt
    sr_pp = out["sharpe"] / math.sqrt(periods_per_year)
    out["sharpe_tstat"] = sr_pp * math.sqrt(n)
    out["psr"] = probabilistic_sharpe(sr_pp, n, skew, kurt, 0.0)
    out["n_trials"] = float(n_trials)
    pp_std = trial_sharpe_std / math.sqrt(periods_per_year) if trial_sharpe_std else None
    if trial_sharpe_std:
        out["trial_sharpe_std"] = float(trial_sharpe_std)
    sr0 = expected_max_sharpe(n_trials, n, pp_std)
    out["dsr_hurdle_sharpe"] = sr0 * math.sqrt(periods_per_year)
    out["dsr"] = probabilistic_sharpe(sr_pp, n, skew, kurt, sr0)

    # Stability: Sharpe per calendar year.
    if isinstance(r.index, pd.DatetimeIndex):
        by_year = r.groupby(r.index.year)
        yearly = {
            int(y): sharpe(g, periods_per_year)
            for y, g in by_year
            if len(g) >= periods_per_year / 4
        }
        vals = [v for v in yearly.values() if np.isfinite(v)]
        if vals:
            out["worst_year_sharpe"] = float(min(vals))
            out["frac_positive_years"] = float(np.mean([v > 0 for v in vals]))
        for y, v in yearly.items():
            out[f"sharpe_{y}"] = v
        monthly = (1.0 + r).groupby([r.index.year, r.index.month]).prod() - 1.0
        out["frac_positive_months"] = float((monthly > 0).mean())

    if turnover is not None:
        t = pd.Series(turnover).reindex(r.index).fillna(0.0)
        out["annual_turnover"] = float(t.mean() * periods_per_year)
    if gross_ret is not None:
        g = pd.Series(gross_ret).reindex(r.index).fillna(0.0)
        out["sharpe_gross"] = sharpe(g, periods_per_year)
        cost = g - r
        out["annual_cost_drag"] = float(cost.mean() * periods_per_year)
        out["sharpe_2x_cost"] = sharpe(g - 2.0 * cost, periods_per_year)

    if benchmark_ret is not None:
        b = pd.Series(benchmark_ret).reindex(r.index).fillna(0.0)
        var_b = float(b.var(ddof=1))
        if var_b > 1e-18:
            beta = float(r.cov(b) / var_b)
            out["beta"] = beta
            out["corr"] = float(r.corr(b))
            out["alpha_ann"] = float((r.mean() - beta * b.mean()) * periods_per_year)
            resid = r - beta * b
            out["alpha_tstat"] = float(resid.mean() / (resid.std(ddof=1) / math.sqrt(n)))
        out["benchmark_sharpe"] = sharpe(b, periods_per_year)
    return out


def evaluate_gates(card: dict[str, float]) -> dict[str, dict]:
    """``{gate_key: {label, value, threshold, passed, hard}}``. A gate whose
    metric is missing counts as failed so nothing promotes by accident."""
    results: dict[str, dict] = {}
    for g in GATES:
        v = card.get(g.metric)
        ok = v is not None and np.isfinite(v)
        if ok:
            if g.op == ">=":
                passed = v >= g.threshold
            elif g.op == "<=":
                passed = v <= g.threshold
            else:  # abs<=
                passed = abs(v) <= g.threshold
        else:
            passed = False
        results[g.key] = {
            "label": g.label,
            "value": float(v) if ok else None,
            "threshold": g.threshold,
            "passed": bool(passed),
            "hard": g.hard,
        }
    return results


def all_hard_gates_pass(gates: dict[str, dict]) -> bool:
    return all(g["passed"] for g in gates.values() if g["hard"])
