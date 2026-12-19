"""Research Lab: ideas, experiments, gates, and quick backtests.

Opens as a page of the main dashboard: ``streamlit run app.py``.
Everything shown here comes from ``data/research_journal.db``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trading.research.candidates import (
    DAYS,
    TrendParams,
    XsParams,
    btc_buy_hold,
    run_weights,
    split_dev_holdout,
    trend_weights,
    universe_and_costs,
    xs_weights,
)
from trading.research.journal import IDEA_STATUSES, OOS_SPLITS, SPLITS, Journal
from trading.research.metrics import TARGET_SHARPE, evaluate_gates, scorecard

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "basket_momentum" / "ohlcv_1d.pkl"
HOLDOUT_START = "2025-11-01"
COLORS = {"strategy": "#2a6fdb", "benchmark": "#9aa3af", "pass": "#1a7f37", "fail": "#cf222e"}

st.set_page_config(page_title="Research Lab · my-fund", page_icon="◈", layout="wide")


@st.cache_resource
def journal() -> Journal:
    return Journal()


@st.cache_data(show_spinner="Loading daily panel…")
def load_panel():
    payload = pd.read_pickle(PANEL)
    return payload["close"], payload["volume"]


def fmt(v, kind="num"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if kind == "pct":
        return f"{v:.1%}"
    return f"{v:.2f}"


def gate_table(gates: dict) -> pd.DataFrame:
    rows = []
    for g in gates.values():
        rows.append({
            "": "✅" if g["passed"] else ("❌" if g["hard"] else "⚠️"),
            "Check": g["label"],
            "Value": None if g["value"] is None else round(g["value"], 3),
            "Blocks promotion": "yes" if g["hard"] else "no",
        })
    return pd.DataFrame(rows)


def equity_figure(frames: dict[str, pd.Series], title: str = "") -> go.Figure:
    fig = go.Figure()
    for name, ret in frames.items():
        eq = (1.0 + ret.fillna(0.0)).cumprod()
        is_bench = "benchmark" in name.lower()
        fig.add_trace(go.Scatter(
            x=eq.index, y=eq.values, name=name, mode="lines",
            line=dict(width=1.5 if is_bench else 2, color=COLORS["benchmark"] if is_bench else None,
                      dash="dot" if is_bench else "solid"),
        ))
    fig.update_layout(title=title, height=360, margin=dict(l=10, r=10, t=40, b=10),
                      yaxis_title="Growth of $1", yaxis_type="log", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15))
    return fig


def drawdown_figure(ret: pd.Series) -> go.Figure:
    eq = (1.0 + ret.fillna(0.0)).cumprod()
    dd = eq / eq.cummax() - 1.0
    fig = go.Figure(go.Scatter(x=dd.index, y=dd.values, fill="tozeroy", mode="lines",
                               line=dict(color=COLORS["fail"], width=1), name="Drawdown"))
    fig.update_layout(height=200, margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=".0%")
    return fig


def yearly_sharpe_figure(metrics: dict) -> go.Figure | None:
    years = sorted((int(k.split("_")[1]), v) for k, v in metrics.items()
                   if k.startswith("sharpe_") and k.split("_")[1].isdigit())
    if not years:
        return None
    xs, ys = zip(*years)
    fig = go.Figure(go.Bar(x=[str(x) for x in xs], y=ys,
                           marker_color=[COLORS["pass"] if y > 0 else COLORS["fail"] for y in ys]))
    fig.add_hline(y=TARGET_SHARPE, line_dash="dash", line_color="#6b7280",
                  annotation_text=f"target {TARGET_SHARPE}")
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Sharpe")
    return fig


j = journal()
st.title("Research Lab")
st.caption(
    f"Target: net out-of-sample Sharpe ≥ {TARGET_SHARPE} that survives every hard gate. "
    "Every run is logged, failures included. The run count feeds the Deflated Sharpe check."
)

board, exps, compare, quick, ideas_tab = st.tabs(
    ["Scoreboard", "Experiments", "Compare", "Quick backtest", "Ideas"]
)

# --------------------------------------------------------------------------- scoreboard
with board:
    ideas = j.ideas()
    allx = j.experiments()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ideas", len(ideas))
    c2.metric("Runs logged", len(allx))
    c3.metric("Runs passing all hard gates", int(allx["passed"].sum()) if not allx.empty else 0)
    oos = allx[allx["split"].isin(OOS_SPLITS)] if not allx.empty else allx
    best = oos["sharpe"].max() if not oos.empty and "sharpe" in oos else float("nan")
    c4.metric("Best out-of-sample Sharpe", fmt(best), delta=None if not np.isfinite(best) else f"{best - TARGET_SHARPE:+.2f} vs target")

    if ideas.empty:
        st.info("Journal is empty. Run `python scripts/research_01_baselines.py` or add an idea in the Ideas tab.")
    else:
        view = ideas[["id", "title", "status", "n_runs", "best_oos_sharpe", "any_passed", "tags", "updated_at"]].copy()
        view["any_passed"] = view["any_passed"].map({1: "✅", 0: "—"}).fillna("—")
        st.dataframe(
            view, hide_index=True, width="stretch",
            column_config={
                "best_oos_sharpe": st.column_config.NumberColumn("Best OOS Sharpe", format="%.2f"),
                "n_runs": st.column_config.NumberColumn("Runs"),
                "any_passed": "Any run passed",
            },
        )
        if not allx.empty:
            st.subheader("All runs: Sharpe vs max drawdown")
            pts = allx.dropna(subset=["sharpe", "max_drawdown"])
            fig = go.Figure()
            for split, g in pts.groupby("split"):
                fig.add_trace(go.Scatter(
                    x=g["max_drawdown"], y=g["sharpe"], mode="markers", name=split,
                    marker=dict(size=10, symbol=["circle" if p else "x" for p in g["passed"]]),
                    text=g["idea_title"] + "<br>" + g["name"] + " (#" + g["id"].astype(str) + ")",
                    hovertemplate="%{text}<br>Sharpe %{y:.2f}<br>Max DD %{x:.0%}<extra></extra>",
                ))
            fig.add_hline(y=TARGET_SHARPE, line_dash="dash", annotation_text="target Sharpe")
            fig.add_vline(x=-0.35, line_dash="dot", annotation_text="DD limit")
            fig.update_layout(height=380, xaxis_tickformat=".0%", xaxis_title="Max drawdown",
                              yaxis_title="Net Sharpe", margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width="stretch")
            st.caption("Circle = passed all hard gates, × = failed at least one. Up and to the right is better.")

# --------------------------------------------------------------------------- experiments
with exps:
    allx = j.experiments()
    if allx.empty:
        st.info("No experiments yet.")
    else:
        f1, f2, f3 = st.columns(3)
        idea_pick = f1.multiselect("Idea", sorted(allx["idea_title"].unique()))
        split_pick = f2.multiselect("Split", list(SPLITS))
        only_pass = f3.checkbox("Only runs passing all hard gates")
        fx = allx
        if idea_pick:
            fx = fx[fx["idea_title"].isin(idea_pick)]
        if split_pick:
            fx = fx[fx["split"].isin(split_pick)]
        if only_pass:
            fx = fx[fx["passed"] == 1]
        cols = ["id", "idea_title", "name", "split", "engine", "n_trials", "sharpe", "sharpe_2x_cost",
                "dsr", "cagr", "max_drawdown", "beta", "annual_turnover", "passed", "period_start", "period_end", "git_sha"]
        st.dataframe(
            fx[[c for c in cols if c in fx]], hide_index=True, width="stretch",
            column_config={
                "sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                "sharpe_2x_cost": st.column_config.NumberColumn("Sharpe 2x cost", format="%.2f"),
                "dsr": st.column_config.NumberColumn("DSR", format="%.2f"),
                "cagr": st.column_config.NumberColumn("CAGR", format="percent"),
                "max_drawdown": st.column_config.NumberColumn("Max DD", format="percent"),
                "beta": st.column_config.NumberColumn("Beta", format="%.2f"),
                "annual_turnover": st.column_config.NumberColumn("Turnover/yr", format="%.1f"),
                "passed": st.column_config.CheckboxColumn("Passed"),
            },
        )
        st.download_button("Download table (CSV)", fx.to_csv(index=False), "experiments.csv", "text/csv")

        if not fx.empty:
            exp_id = st.selectbox(
                "Inspect run", fx["id"].tolist(),
                format_func=lambda i: f"#{i} · {fx.set_index('id').loc[i, 'idea_title']} · {fx.set_index('id').loc[i, 'name']}",
            )
            e = j.experiment(int(exp_id))
            m = e["metrics"]
            k = st.columns(6)
            k[0].metric("Sharpe", fmt(m.get("sharpe")))
            k[1].metric("Sharpe @2x cost", fmt(m.get("sharpe_2x_cost")))
            k[2].metric("Deflated Sharpe", fmt(m.get("dsr")), help=f"P(true Sharpe > best-of-{e['n_trials']}-trials luck)")
            k[3].metric("CAGR", fmt(m.get("cagr"), "pct"))
            k[4].metric("Max drawdown", fmt(m.get("max_drawdown"), "pct"))
            k[5].metric("Beta to BTC", fmt(m.get("beta")))

            left, right = st.columns([2, 1])
            try:
                rets = j.returns(int(exp_id))
                series = {"Strategy": rets["net_ret"]}
                if "benchmark_ret" in rets:
                    series["Benchmark (BTC buy & hold)"] = rets["benchmark_ret"]
                left.plotly_chart(equity_figure(series), width="stretch")
                left.plotly_chart(drawdown_figure(rets["net_ret"]), width="stretch")
            except FileNotFoundError:
                left.warning("Return series file missing for this run.")
            right.markdown("**Gates**")
            right.dataframe(gate_table(e["gates"]), hide_index=True, width="stretch")
            yfig = yearly_sharpe_figure(m)
            if yfig:
                right.markdown("**Sharpe by year**")
                right.plotly_chart(yfig, width="stretch")
            art = Path(e["artifact_dir"])
            art = art if art.is_absolute() else ROOT / art
            if (art / "folds.csv").exists():
                st.markdown("**Walk-forward folds**: config chosen on each training window, scored on the next test window")
                st.dataframe(pd.read_csv(art / "folds.csv").round(3), hide_index=True, width="stretch")
            if (art / "grid_sharpes.csv").exists():
                gs = pd.read_csv(art / "grid_sharpes.csv", index_col=0).iloc[:, 0].sort_values()
                fig = go.Figure(go.Bar(x=gs.values, y=gs.index, orientation="h", marker_color=COLORS["strategy"]))
                fig.add_vline(x=m.get("sharpe", 0), line_dash="dash", annotation_text="walk-forward result")
                fig.update_layout(height=40 + 22 * len(gs), margin=dict(l=10, r=10, t=10, b=10),
                                  xaxis_title="Sharpe of each grid config over the whole test span")
                st.markdown("**Parameter robustness**: a plateau (similar bars) is good, one tall bar is luck")
                st.plotly_chart(fig, width="stretch")
            with st.expander("Parameters, data, cost model, all metrics"):
                st.json({
                    "params": e["params"], "split": e["split"], "engine": e["engine"],
                    "universe": e["universe"], "timeframe": e["timeframe"],
                    "period": [e["period_start"], e["period_end"]], "cost_model": e["cost_model"],
                    "git_sha": e["git_sha"], "n_trials": e["n_trials"], "metrics": m,
                })
            note = st.text_area("Notes on this run", value=e.get("notes") or "", key=f"note_{exp_id}")
            if st.button("Save note", key=f"save_{exp_id}"):
                j.add_note(int(exp_id), note)
                st.success("Saved.")

# --------------------------------------------------------------------------- compare
with compare:
    allx = j.experiments()
    if allx.empty:
        st.info("No experiments yet.")
    else:
        picks = st.multiselect(
            "Runs to compare", allx["id"].tolist(), default=allx["id"].tolist()[:3],
            format_func=lambda i: f"#{i} {allx.set_index('id').loc[i, 'name']} ({allx.set_index('id').loc[i, 'split']})",
        )
        if picks:
            series, rows = {}, []
            for i in picks:
                e = j.experiment(int(i))
                try:
                    series[f"#{i} {e['name']}"] = j.returns(int(i))["net_ret"]
                except FileNotFoundError:
                    continue
                rows.append({"run": f"#{i} {e['name']}", "split": e["split"], "engine": e["engine"],
                             **{k: e["metrics"].get(k) for k in ("sharpe", "sharpe_2x_cost", "dsr", "cagr",
                                                                 "ann_vol", "max_drawdown", "beta", "annual_turnover")}})
            st.plotly_chart(equity_figure(series), width="stretch")
            st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
            st.caption("Compare runs on the same dates. Equity curves from different periods are not comparable.")

# --------------------------------------------------------------------------- quick backtest
with quick:
    if not PANEL.exists():
        st.warning("Daily panel not found. Run `python scripts/crypto_11_basket_momentum_phase0.py` once to build it.")
    else:
        closes, volume = load_panel()
        st.markdown(
            f"Backtest a candidate on the cached Binance daily panel ({closes.index.min():%Y-%m-%d} → "
            f"{closes.index.max():%Y-%m-%d}). The holdout from **{HOLDOUT_START}** is locked by default."
        )
        kind = st.radio("Strategy", ["Multi-horizon trend (long/flat)", "Cross-sectional L/S"], horizontal=True)
        a, b, c = st.columns(3)
        if kind.startswith("Multi"):
            lbs = a.multiselect("Lookbacks (days)", [10, 20, 40, 60, 90, 120, 180], default=[20, 60, 120])
            target_vol = b.slider("Target vol (annual)", 0.10, 0.60, 0.30, 0.05)
            rebal = c.select_slider("Rebalance every (days)", [1, 3, 7, 14, 30], value=7)
            univ_n = a.select_slider("Universe size (PIT top-N by volume)", [5, 10, 20, 30, 50], value=20)
            vol_method = b.selectbox("Sizing", ["portfolio", "naive"])
            params = TrendParams(lookbacks=tuple(sorted(lbs)) or (60,), target_vol=target_vol, rebal_days=rebal,
                                 universe_n=univ_n, vol_method=vol_method)
        else:
            lb = a.select_slider("Lookback (days)", [3, 7, 14, 30, 60, 90], value=30)
            skip = b.select_slider("Skip recent days", [0, 1, 3, 7], value=3)
            rev = c.checkbox("Reversal instead of momentum")
            rebal = a.select_slider("Rebalance every (days)", [1, 3, 7, 14, 30], value=7)
            univ_n = b.select_slider("Universe size", [10, 20, 30, 50], value=30)
            params = XsParams(lookback=lb, skip=skip, reverse=rev, rebal_days=rebal, universe_n=univ_n)
        use_holdout = st.checkbox("Unlock holdout (use once per idea, after tuning is finished)")

        if st.button("Run backtest", type="primary"):
            with st.spinner("Backtesting…"):
                univ, cost = universe_and_costs(closes, volume, universe_n=params.universe_n)
                w = trend_weights(closes, univ, params) if isinstance(params, TrendParams) else xs_weights(closes, univ, params)
                run = run_weights(closes, w, cost)
                start = closes.index[0] + pd.Timedelta(days=150)
                net = run.net_ret[run.net_ret.index >= start]
                dev, hold = split_dev_holdout(net, HOLDOUT_START)
                period = net if use_holdout else dev
                btc = btc_buy_hold(closes).reindex(period.index)
                card = scorecard(period, periods_per_year=DAYS, gross_ret=run.gross_ret.reindex(period.index),
                                 turnover=run.turnover.reindex(period.index), benchmark_ret=btc)
                st.session_state["qb"] = dict(params=params, period=period, run=run, btc=btc, card=card,
                                              split="holdout" if use_holdout else "in_sample")
        qb = st.session_state.get("qb")
        if qb:
            card = qb["card"]
            gates = evaluate_gates(card)
            k = st.columns(5)
            k[0].metric("Sharpe", fmt(card.get("sharpe")), delta=f"{card.get('sharpe', 0) - TARGET_SHARPE:+.2f} vs target")
            k[1].metric("Sharpe @2x cost", fmt(card.get("sharpe_2x_cost")))
            k[2].metric("Max drawdown", fmt(card.get("max_drawdown"), "pct"))
            k[3].metric("Beta to BTC", fmt(card.get("beta")))
            k[4].metric("Turnover / yr", fmt(card.get("annual_turnover")))
            l, r = st.columns([2, 1])
            l.plotly_chart(equity_figure({"Strategy": qb["period"], "Benchmark (BTC buy & hold)": qb["btc"]}),
                           width="stretch")
            r.dataframe(gate_table(gates), hide_index=True, width="stretch")
            r.caption("Unlogged quick runs show DSR for 1 trial. Logging counts this run toward the idea's trials.")

            ideas = j.ideas()
            if not ideas.empty:
                st.markdown("**Log this run**")
                lc1, lc2 = st.columns([2, 1])
                target_idea = lc1.selectbox("Idea", ideas["id"].tolist(),
                                            format_func=lambda i: ideas.set_index("id").loc[i, "title"])
                run_name = lc2.text_input("Run name", value="ui_quick_run")
                if st.button("Log to journal"):
                    p = qb["period"]
                    res = j.log_run(
                        int(target_idea), run_name, p, periods_per_year=DAYS, split=qb["split"],
                        params=qb["params"].to_dict(), gross_ret=qb["run"].gross_ret.reindex(p.index),
                        turnover=qb["run"].turnover.reindex(p.index), benchmark_ret=qb["btc"],
                        universe=f"PIT top-{qb['params'].universe_n} Binance spot", timeframe="1d",
                        cost_model="fee 10bps + ADV-scaled slippage", notes="logged from Research Lab UI",
                    )
                    st.success(f"Logged as experiment #{res.experiment_id} "
                               f"({'PASSED' if res.passed else 'failed'} hard gates, n_trials={res.metrics.get('n_trials'):.0f}).")

        st.divider()
        st.markdown("**TWSQ confirmation** runs the trend book through the TWSQ backtester and logs it next to the "
                    "vectorised result. Takes ~30 s and needs network on first run (downloads bars).")
        t1, t2, t3 = st.columns(3)
        ts_start = t1.text_input("Start", "2022-06-01")
        ts_end = t2.text_input("End", "2025-10-31")
        twsq_costs = t3.selectbox("Costs", ["TWSQ default (26 bps + 10 bps slip)", "Binance-like (10 bps + 5 bps slip)"])
        if st.button("Run TWSQ confirmation"):
            cmd = [sys.executable, str(ROOT / "scripts" / "research_02_twsq_confirm.py"), "--start", ts_start, "--end", ts_end]
            if twsq_costs.startswith("Binance"):
                cmd += ["--taker-fee", "0.001", "--slip", "0.0005"]
            with st.spinner("Running TWSQ backtest…"):
                proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
            tail = [ln for ln in proc.stdout.replace("\r", "\n").splitlines()
                    if ln.startswith(("TWSQ ", "Vectorized", "Gap"))]
            if proc.returncode == 0:
                st.code("\n".join(tail) or proc.stdout[-1500:])
            else:
                st.error("TWSQ run failed")
                st.code(proc.stderr[-3000:])

# --------------------------------------------------------------------------- ideas
with ideas_tab:
    with st.form("new_idea", clear_on_submit=True):
        st.markdown("**New idea**: write the hypothesis *before* backtesting it.")
        title = st.text_input("Title", placeholder="e.g. Funding-rate carry on top-10 perps")
        hyp = st.text_area("Hypothesis (what should happen, and why it should persist)")
        rat = st.text_area("Economic rationale / who is on the other side")
        tags = st.text_input("Tags", placeholder="carry, perps, market-neutral")
        author = st.text_input("Author")
        if st.form_submit_button("Add idea") and title and hyp:
            j.add_idea(title, hyp, rationale=rat, tags=tags, author=author)
            st.success(f"Added: {title}")

    ideas = j.ideas()
    if not ideas.empty:
        st.markdown("**Update an idea**")
        pick = st.selectbox("Idea", ideas["id"].tolist(), format_func=lambda i: ideas.set_index("id").loc[i, "title"],
                            key="idea_edit")
        row = ideas.set_index("id").loc[pick]
        st.markdown(f"> {row['hypothesis']}")
        if row["rationale"]:
            st.caption(row["rationale"])
        s1, s2 = st.columns([1, 3])
        new_status = s1.selectbox("Status", IDEA_STATUSES, index=IDEA_STATUSES.index(row["status"]))
        new_notes = s2.text_area("Conclusion / notes", value=row["notes"] or "")
        if new_status in ("paper", "live"):
            passed = j.experiments(int(pick))
            oos_pass = passed[(passed["passed"] == 1) & passed["split"].isin(OOS_SPLITS)]
            if oos_pass.empty:
                st.warning("No out-of-sample run of this idea has passed all hard gates yet.")
        if st.button("Save idea"):
            j.update_idea(int(pick), status=new_status, notes=new_notes)
            st.success("Saved.")
