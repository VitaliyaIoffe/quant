from pathlib import Path

import pandas as pd

from trading.research import PerfReport
from trading.research.report import reports_to_metrics_frame, write_class_report


def test_write_class_report(tmp_path: Path):
    named = {
        "a": PerfReport(0.1, 0.2, 0.3, 0.5, -0.1, 0.01, 0.8, 3, 0.05),
        "b": PerfReport(-0.05, -0.1, 0.2, -0.4, -0.2, -0.02, 0.5, 1, 0.02),
    }
    metrics = reports_to_metrics_frame(named)
    out = write_class_report(
        tmp_path / "report.html",
        title="Test Report",
        symbol="BTC/USDT",
        timeframe="1h",
        cost_bps=20,
        metrics=metrics,
        notes=["note one"],
        image_paths=[],
    )
    text = out.read_text()
    assert "Test Report" in text
    assert "BTC/USDT" in text
    assert "note one" in text
    assert isinstance(metrics, pd.DataFrame)
    assert len(metrics) == 2
