"""Walk-forward selection over a pre-declared parameter grid.

Each grid config is backtested once over the whole period. That is valid only
because every strategy in ``candidates``/``carry`` is causal: the weight for
day t uses data up to t. For each fold, the config with the best Sharpe on the
training window is chosen, and its returns over the following test window are
kept. Test windows are stitched into one out-of-sample series.

Train/test windows are fixed calendar dates (see :func:`fold_dates`) so that
different strategies get identical folds and can be combined later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from trading.research.candidates import PanelRun
from trading.research.metrics import sharpe


@dataclass
class WalkForward:
    net_ret: pd.Series
    gross_ret: pd.Series
    turnover: pd.Series
    gross_exposure: pd.Series
    folds: pd.DataFrame
    n_configs: int
    # each config's Sharpe over the whole stitched test span: the spread is
    # what the Deflated Sharpe should use (see metrics.expected_max_sharpe)
    config_test_sharpes: pd.Series


def fold_dates(
    start: str, end: str, *, train_days: int = 730, test_days: int = 182
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Rolling ``(train_start, test_start, test_end)`` tuples. ``end`` is
    exclusive and is where the locked holdout begins."""
    s, e = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    out = []
    test_start = s + pd.Timedelta(days=train_days)
    while test_start < e:
        test_end = min(test_start + pd.Timedelta(days=test_days), e)
        out.append((test_start - pd.Timedelta(days=train_days), test_start, test_end))
        test_start = test_end
    return out


def walk_forward(
    runs: dict[str, PanelRun],
    folds: list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]],
    *,
    periods_per_year: float = 365,
    switch_cost_bps: float = 40.0,
) -> WalkForward:
    """``switch_cost_bps`` is charged per unit of weight changed when the
    chosen config changes at a fold boundary (moving from the old book to the
    new one), on the first day of the test window."""
    if not runs:
        raise ValueError("empty grid")
    rows, parts = [], {"net": [], "gross": [], "turn": [], "expo": []}
    prev_label: str | None = None
    for k, (tr_s, te_s, te_e) in enumerate(folds, start=1):
        scores = {}
        for label, run in runs.items():
            r = run.net_ret
            scores[label] = sharpe(r[(r.index >= tr_s) & (r.index < te_s)], periods_per_year)
        finite = {k_: v for k_, v in scores.items() if np.isfinite(v)}
        if not finite:
            continue
        best = max(finite, key=finite.get)
        run = runs[best]
        m = (run.net_ret.index >= te_s) & (run.net_ret.index < te_e)
        net, turn = run.net_ret[m].copy(), run.turnover[m].copy()
        switch = 0.0
        if prev_label is not None and prev_label != best and len(net):
            # positions held on the first test day: weights decided the day before
            day0 = net.index[0]
            old = runs[prev_label].weights.shift(1).reindex([day0]).fillna(0.0).iloc[0]
            new = run.weights.shift(1).reindex([day0]).fillna(0.0).iloc[0]
            switch = float((new - old.reindex(new.index).fillna(0.0)).abs().sum())
            net.iloc[0] -= switch * switch_cost_bps * 1e-4
            turn.iloc[0] += switch
        prev_label = best
        parts["net"].append(net)
        parts["gross"].append(run.gross_ret[m])
        parts["turn"].append(turn)
        parts["expo"].append(run.gross_exposure[m])
        rows.append({
            "fold": k, "train_start": tr_s.date(), "test_start": te_s.date(), "test_end": te_e.date(),
            "chosen": best, "train_sharpe": finite[best],
            "test_sharpe": sharpe(net, periods_per_year),
            "test_return": float((1 + net).prod() - 1),
            "switch_turnover": switch,
            "median_train_sharpe_of_grid": float(np.median(list(finite.values()))),
        })
    if not rows:
        raise RuntimeError("no fold had a finite training Sharpe")
    cat = lambda xs: pd.concat(xs).sort_index()  # noqa: E731
    span_s, span_e = folds[0][1], folds[-1][2]
    cfg_sr = pd.Series({
        label: sharpe(r.net_ret[(r.net_ret.index >= span_s) & (r.net_ret.index < span_e)], periods_per_year)
        for label, r in runs.items()
    })
    return WalkForward(
        net_ret=cat(parts["net"]).rename("net_ret"),
        gross_ret=cat(parts["gross"]).rename("gross_ret"),
        turnover=cat(parts["turn"]).rename("turnover"),
        gross_exposure=cat(parts["expo"]),
        folds=pd.DataFrame(rows),
        n_configs=len(runs),
        config_test_sharpes=cfg_sr,
    )
