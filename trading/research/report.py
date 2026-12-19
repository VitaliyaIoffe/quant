"""Class-project metrics report (HTML)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from trading.research import PerfReport, report_to_series


def _fmt_pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def _fmt_num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def metrics_table_html(table: pd.DataFrame) -> str:
    cols = [
        "total_return",
        "ann_return",
        "ann_vol",
        "sharpe",
        "max_drawdown",
        "alpha",
        "beta",
        "n_trades",
        "avg_turnover",
    ]
    present = [c for c in cols if c in table.columns]
    frame = table[present].copy()
    for c in ("total_return", "ann_return", "ann_vol", "max_drawdown", "alpha"):
        if c in frame.columns:
            frame[c] = frame[c].map(_fmt_pct)
    if "sharpe" in frame.columns:
        frame["sharpe"] = frame["sharpe"].map(lambda x: _fmt_num(float(x), 2))
    if "beta" in frame.columns:
        frame["beta"] = frame["beta"].map(lambda x: _fmt_num(float(x), 2))
    if "avg_turnover" in frame.columns:
        frame["avg_turnover"] = frame["avg_turnover"].map(lambda x: _fmt_num(float(x), 3))
    if "n_trades" in frame.columns:
        frame["n_trades"] = frame["n_trades"].map(lambda x: str(int(x)))
    return frame.to_html(classes="metrics", border=0)


def build_class_report_html(
    *,
    title: str,
    symbol: str,
    timeframe: str,
    cost_bps: float,
    metrics: pd.DataFrame,
    notes: list[str] | None = None,
    image_paths: list[str] | None = None,
) -> str:
    notes = notes or []
    image_paths = image_paths or []
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    note_li = "\n".join(f"<li>{n}</li>" for n in notes)
    imgs = "\n".join(
        f'<figure><img src="{p}" alt="{Path(p).stem}"/><figcaption>{Path(p).stem}</figcaption></figure>'
        for p in image_paths
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{title}</title>
  <style>
    body {{ font-family: Georgia, "Times New Roman", serif; margin: 2rem auto; max-width: 960px; color: #1a1a1a; }}
    h1, h2 {{ font-family: "Helvetica Neue", Arial, sans-serif; }}
    .meta {{ color: #555; margin-bottom: 1.5rem; }}
    table.metrics {{ border-collapse: collapse; width: 100%; margin: 1rem 0; font-size: 0.92rem; }}
    table.metrics th, table.metrics td {{ border-bottom: 1px solid #ddd; padding: 0.45rem 0.55rem; text-align: right; }}
    table.metrics th:first-child, table.metrics td:first-child {{ text-align: left; }}
    img {{ max-width: 100%; height: auto; border: 1px solid #eee; }}
    figcaption {{ color: #666; font-size: 0.85rem; margin-top: 0.25rem; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <div class="meta">
    Symbol: <strong>{symbol}</strong> · Timeframe: <strong>{timeframe}</strong> ·
    Cost assumption: <strong>{cost_bps:.0f} bps</strong> (fee + slippage) ·
    Generated: {generated}
  </div>
  <h2>Performance metrics</h2>
  <p>Returns, volatility, Sharpe, max drawdown, alpha and beta versus buy-and-hold.</p>
  {metrics_table_html(metrics)}
  <h2>Notes</h2>
  <ul>
    {note_li}
  </ul>
  <h2>Figures</h2>
  {imgs}
</body>
</html>
"""


def write_class_report(
    path: str | Path,
    *,
    title: str,
    symbol: str,
    timeframe: str,
    cost_bps: float,
    metrics: pd.DataFrame,
    notes: list[str] | None = None,
    image_paths: list[str] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = build_class_report_html(
        title=title,
        symbol=symbol,
        timeframe=timeframe,
        cost_bps=cost_bps,
        metrics=metrics,
        notes=notes,
        image_paths=image_paths,
    )
    out.write_text(html, encoding="utf-8")
    return out


def reports_to_metrics_frame(named: dict[str, PerfReport]) -> pd.DataFrame:
    return pd.DataFrame([report_to_series(name, rep) for name, rep in named.items()])
