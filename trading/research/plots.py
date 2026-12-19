"""Save research figures for the class-project tournament."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def plot_sharpe_heatmap(
    multi: pd.DataFrame,
    *,
    out_path: str | Path,
    title: str = "Hypothesis Sharpe by symbol (net of costs)",
) -> Path:
    """Pivot multi-asset tournament into a symbol × hypothesis Sharpe heatmap."""
    pivot = multi.pivot_table(
        index="hypothesis", columns="symbol", values="sharpe", aggfunc="first"
    )
    # Put stronger average Sharpe first for readability
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(10, max(4, 0.45 * len(pivot))))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=-5, vmax=5)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(list(pivot.columns), rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(list(pivot.index))
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Sharpe")

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_jit_grid_heatmap(
    grid: pd.DataFrame,
    *,
    out_path: str | Path,
    move_quantile: float = 0.9,
    title: str | None = None,
) -> Path:
    """Heatmap of JIT Sharpe over vol_mult × hold_bars for a fixed quantile."""
    subset = grid[grid["move_quantile"] == move_quantile]
    if subset.empty:
        # fall back to the most common quantile in the grid
        move_quantile = float(grid["move_quantile"].mode().iloc[0])
        subset = grid[grid["move_quantile"] == move_quantile]

    pivot = subset.pivot_table(
        index="vol_mult", columns="hold_bars", values="sharpe", aggfunc="first"
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=-5, vmax=5)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(i) for i in pivot.index])
    ax.set_xlabel("hold_bars")
    ax.set_ylabel("vol_mult")
    ax.set_title(title or f"H4 JIT Sharpe grid (q={move_quantile})")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label="Sharpe")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_burst_grid_heatmap(
    grid: pd.DataFrame,
    *,
    out_path: str | Path,
    mom_lookback: int = 3,
    title: str | None = None,
) -> Path:
    subset = grid[grid["mom_lookback"] == mom_lookback]
    if subset.empty:
        mom_lookback = int(grid["mom_lookback"].mode().iloc[0])
        subset = grid[grid["mom_lookback"] == mom_lookback]
    pivot = subset.pivot_table(
        index="burst_mult", columns="hold_bars", values="sharpe", aggfunc="first"
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=-2, vmax=3)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(i) for i in pivot.index])
    ax.set_xlabel("hold_bars")
    ax.set_ylabel("burst_mult")
    ax.set_title(title or f"H7 quiet→burst Sharpe grid (L={mom_lookback})")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label="Sharpe")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_equity_comparison(
    curves: dict[str, pd.Series],
    *,
    out_path: str | Path,
    title: str = "Strategy equity comparison (net)",
) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, curve in curves.items():
        curve.plot(ax=ax, label=name, lw=1.6 if name != "buy&hold" else 1.0, alpha=0.9)
    ax.legend()
    ax.set_title(title)
    ax.set_ylabel("Equity (start=1)")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_top_hypotheses_bars(
    multi: pd.DataFrame,
    *,
    symbol: str,
    out_path: str | Path,
    top_n: int = 8,
) -> Path:
    subset = (
        multi[multi["symbol"] == symbol]
        .sort_values("sharpe", ascending=False)
        .head(top_n)
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = ["#0f766e" if s >= 0 else "#b91c1c" for s in subset["sharpe"]]
    ax.barh(subset["hypothesis"][::-1], subset["sharpe"][::-1], color=colors[::-1])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Sharpe")
    ax.set_title(f"Top hypotheses · {symbol}")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_performance_table_bars(
    table: pd.DataFrame,
    *,
    out_path: str | Path,
    metric: str = "sharpe",
    title: str = "Strategy performance",
) -> Path:
    data = table.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.4 * len(data))))
    colors = ["#0f766e" if v >= 0 else "#b91c1c" for v in data[metric]]
    ax.barh(data.index.astype(str), data[metric], color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(metric)
    ax.set_title(title)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ensemble_weight_heatmap(
    search: pd.DataFrame,
    *,
    out_path: str | Path,
    x_col: str = "w_quiet_burst",
    y_col: str = "w_momentum",
    title: str = "Ensemble Sharpe by weights",
) -> Path:
    """
    For 3-weight searches, slice at the median w_reversal (or closest available)
    and plot momentum × quiet_burst Sharpe heatmap.
    """
    df = search.copy()
    if "w_reversal" in df.columns:
        target = float(df["w_reversal"].median())
        df = df.iloc[(df["w_reversal"] - target).abs().argsort()[:]]
        # keep rows near the median reversal weight
        df = df[np.isclose(df["w_reversal"], target, atol=0.26)]
    pivot = df.pivot_table(index=y_col, columns=x_col, values="sharpe", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=-2, vmax=5)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{c:.2f}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{i:.2f}" for i in pivot.index])
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label="Sharpe")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.iloc[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_tournament_plots(
    *,
    multi: pd.DataFrame,
    jit_grid: pd.DataFrame,
    burst_grid: pd.DataFrame,
    equity_curves: dict[str, pd.Series],
    plots_dir: str | Path = "data/research_plots",
    focus_symbol: str = "BTC/USDT",
) -> list[Path]:
    plots_dir = _ensure_dir(plots_dir)
    saved = [
        plot_sharpe_heatmap(multi, out_path=plots_dir / "sharpe_heatmap.png"),
        plot_top_hypotheses_bars(
            multi,
            symbol=focus_symbol,
            out_path=plots_dir / "btc_top_hypotheses.png",
        ),
        plot_jit_grid_heatmap(jit_grid, out_path=plots_dir / "jit_grid_heatmap.png"),
        plot_burst_grid_heatmap(
            burst_grid, out_path=plots_dir / "burst_grid_heatmap.png"
        ),
        plot_equity_comparison(
            equity_curves, out_path=plots_dir / "equity_comparison.png"
        ),
    ]
    return saved
