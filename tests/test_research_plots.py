"""Tests for research plot exporters (no network)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trading.research.plots import (
    plot_burst_grid_heatmap,
    plot_equity_comparison,
    plot_jit_grid_heatmap,
    plot_sharpe_heatmap,
    plot_top_hypotheses_bars,
)


def test_plot_exporters_write_png(tmp_path: Path):
    multi = pd.DataFrame(
        [
            {"symbol": "BTC/USDT", "hypothesis": "H1", "sharpe": 1.2},
            {"symbol": "BTC/USDT", "hypothesis": "H4", "sharpe": -0.5},
            {"symbol": "ETH/USDT", "hypothesis": "H1", "sharpe": 0.2},
            {"symbol": "ETH/USDT", "hypothesis": "H4", "sharpe": -1.1},
        ]
    )
    jit = pd.DataFrame(
        [
            {"vol_mult": 2.0, "hold_bars": 1, "move_quantile": 0.9, "sharpe": -1.0},
            {"vol_mult": 2.0, "hold_bars": 3, "move_quantile": 0.9, "sharpe": -0.5},
            {"vol_mult": 3.0, "hold_bars": 1, "move_quantile": 0.9, "sharpe": -0.8},
            {"vol_mult": 3.0, "hold_bars": 3, "move_quantile": 0.9, "sharpe": -0.2},
        ]
    )
    burst = pd.DataFrame(
        [
            {"burst_mult": 2.0, "hold_bars": 2, "mom_lookback": 3, "sharpe": 0.5},
            {"burst_mult": 2.0, "hold_bars": 4, "mom_lookback": 3, "sharpe": 1.0},
            {"burst_mult": 3.0, "hold_bars": 2, "mom_lookback": 3, "sharpe": 0.8},
            {"burst_mult": 3.0, "hold_bars": 4, "mom_lookback": 3, "sharpe": 1.5},
        ]
    )
    idx = pd.date_range("2024-01-01", periods=20, freq="h", tz="UTC")
    curves = {
        "strat": pd.Series(np.linspace(1, 1.1, 20), index=idx),
        "buy&hold": pd.Series(np.linspace(1, 1.05, 20), index=idx),
    }

    paths = [
        plot_sharpe_heatmap(multi, out_path=tmp_path / "heat.png"),
        plot_top_hypotheses_bars(multi, symbol="BTC/USDT", out_path=tmp_path / "bars.png"),
        plot_jit_grid_heatmap(jit, out_path=tmp_path / "jit.png"),
        plot_burst_grid_heatmap(burst, out_path=tmp_path / "burst.png"),
        plot_equity_comparison(curves, out_path=tmp_path / "eq.png"),
    ]
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
