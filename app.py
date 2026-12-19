"""Local paper-trading dashboard. Run: streamlit run app.py."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import plotly.express as px
import streamlit as st

from trading.brokers import available_brokers, run_broker_cycle
from trading.controls import ControlPlane
from trading.crypto.backtest import run_strategy_backtest
from trading.crypto.bot import flatten_paper_position
from trading.crypto.config import CryptoConfig
from trading.crypto.market import fetch_ohlcv, make_exchange
from trading.domain import BrokerProfile, RunConfig, StrategyConfig
from trading.research import (
    build_component_signals,
    combine_signals,
    ensemble_weight_search,
    report_to_series,
    strategy_performance_table,
    unconstrained_backtest,
)
from trading.store import TradingStore
from trading.strategies import available_strategies, default_parameters

st.set_page_config(page_title="my-fund", page_icon="◈", layout="wide")


@st.cache_resource
def get_store() -> TradingStore:
    return TradingStore()


store = get_store()
controls = ControlPlane(store)
base_config = CryptoConfig.from_env()

st.title("my-fund")
st.caption("Paper-only quant dashboard · strategy → risk → execution")

state = store.get_controls()
with st.sidebar:
    st.header("Trading controls")
    if state["kill_switch"]:
        st.error("KILL SWITCH ARMED")
    else:
        st.success("Paper engine armed")
    st.caption(f"Mode: {state['mode']} · PAPER ONLY: {state['paper_only']}")
    reason = st.text_input("Control reason", value="dashboard action")

    arm_col, disarm_col = st.columns(2)
    if arm_col.button("ARM KILL SWITCH", type="primary", use_container_width=True):
        controls.arm_kill_switch(reason or "armed from dashboard")
        st.rerun()
    if disarm_col.button("Disarm", use_container_width=True):
        controls.disarm_kill_switch(reason or "disarmed from dashboard")
        st.rerun()

    if st.button("Observe only", use_container_width=True):
        store.update_controls(mode="observe", reason=reason or "observe mode")
        st.rerun()
    if st.button("Enable paper cycles", use_container_width=True):
        store.update_controls(mode="paper", paper_only=True, reason=reason or "paper mode")
        st.rerun()

    st.divider()
    st.header("Strategy instance")
    broker_id = st.selectbox(
        "Broker",
        options=list(available_brokers()),
        format_func=lambda key: available_brokers()[key].label,
    )
    strategy_id = st.selectbox(
        "Strategy",
        options=list(available_strategies()),
        format_func=lambda key: f"{key} — {available_strategies()[key]}",
    )
    profile_id = st.text_input("Strategy profile ID", value=f"{strategy_id}_primary")
    profile_enabled = st.toggle("Profile enabled", value=True)
    default_symbol = "AAPL" if broker_id == "ibkr_paper" else base_config.symbol
    symbol = st.text_input("Symbol", value=default_symbol).upper()
    tf_options = ["5m", "15m", "1h", "4h", "1d"]
    tf_default = 4 if broker_id == "ibkr_paper" else 2
    timeframe = st.selectbox("Timeframe", tf_options, index=tf_default)
    if broker_id == "ibkr_paper":
        st.caption("IBKR paper: TWS/Gateway on port 7497/4002. Target qty is rounded to whole shares.")
    defaults = default_parameters(strategy_id)
    if strategy_id == "moving_average":
        lookback = st.slider(
            "MA window",
            min_value=5,
            max_value=200,
            value=int(defaults.get("window", base_config.ma_window)),
        )
        vol_mult = 3.0
        hold_bars = 3
        burst_mult = 2.0
        mom_lookback = 3
        w_momentum = 0.7
        w_reversal = 0.1
        w_quiet_burst = 0.2
    elif strategy_id == "jit_liquidity":
        lookback = st.slider(
            "Volume window",
            min_value=12,
            max_value=168,
            value=int(defaults.get("vol_window", 48)),
        )
        vol_mult = st.slider(
            "Volume spike multiple",
            min_value=1.5,
            max_value=6.0,
            value=float(defaults.get("vol_mult", 3.0)),
            step=0.5,
        )
        hold_bars = st.slider(
            "Hold bars after spike",
            min_value=1,
            max_value=12,
            value=int(defaults.get("hold_bars", 3)),
        )
        burst_mult = 2.0
        mom_lookback = 3
        w_momentum = 0.7
        w_reversal = 0.1
        w_quiet_burst = 0.2
    elif strategy_id == "quiet_burst":
        lookback = st.slider(
            "Quiet window",
            min_value=6,
            max_value=72,
            value=int(defaults.get("quiet_window", 24)),
        )
        burst_mult = st.slider(
            "Burst multiple",
            min_value=1.5,
            max_value=5.0,
            value=float(defaults.get("burst_mult", 2.0)),
            step=0.5,
        )
        mom_lookback = st.slider(
            "Burst momentum lookback",
            min_value=1,
            max_value=12,
            value=int(defaults.get("mom_lookback", 3)),
        )
        hold_bars = st.slider(
            "Hold bars after burst",
            min_value=1,
            max_value=12,
            value=int(defaults.get("hold_bars", 4)),
        )
        vol_mult = 3.0
        w_momentum = 0.7
        w_reversal = 0.1
        w_quiet_burst = 0.2
    elif strategy_id == "ensemble":
        st.caption("Ensemble weights (relative; normalized automatically)")
        w_momentum = st.slider(
            "Weight · momentum",
            0.0,
            1.0,
            float(defaults.get("w_momentum", 0.7)),
            0.05,
        )
        w_quiet_burst = st.slider(
            "Weight · quiet_burst",
            0.0,
            1.0,
            float(defaults.get("w_quiet_burst", 0.2)),
            0.05,
        )
        w_reversal = st.slider(
            "Weight · reversal",
            0.0,
            1.0,
            float(defaults.get("w_reversal", 0.1)),
            0.05,
        )
        lookback = st.slider(
            "Momentum lookback",
            min_value=1,
            max_value=168,
            value=int(defaults.get("mom_lookback", 48)),
        )
        mom_lookback = lookback
        hold_bars = int(defaults.get("hold_bars", 4))
        burst_mult = float(defaults.get("burst_mult", 3.0))
        vol_mult = 3.0
    else:
        lookback = st.slider(
            "Lookback (bars)",
            min_value=1,
            max_value=168,
            value=int(defaults.get("lookback", 48 if strategy_id == "momentum" else 1)),
        )
        vol_mult = 3.0
        hold_bars = 3
        burst_mult = 2.0
        mom_lookback = 3
        w_momentum = 0.7
        w_reversal = 0.1
        w_quiet_burst = 0.2
    notional = st.number_input(
        "Target notional (USDT)", min_value=10.0, value=base_config.position_notional, step=100.0
    )
    max_position = st.number_input(
        "Max position (base asset)", min_value=0.0001, value=base_config.max_position
    )
    max_order_size = st.number_input(
        "Max order size (base asset)", min_value=0.0001, value=base_config.max_order_size
    )
    max_order_notional = st.number_input(
        "Max order notional (USDT)", min_value=10.0, value=notional, step=100.0
    )
    max_daily_loss = st.number_input(
        "Daily loss stop (USDT)", min_value=0.0, value=500.0, step=50.0
    )
    max_drawdown_pct = st.slider("Max drawdown (%)", 1, 100, 10)
    max_orders_per_day = st.number_input(
        "Max orders per day", min_value=1, value=10, step=1
    )

config = replace(
    base_config,
    exchange_id=base_config.exchange_id,
    symbol=symbol,
    timeframe=timeframe,
    ma_window=lookback if strategy_id == "moving_average" else base_config.ma_window,
    position_notional=notional,
    max_position=max_position,
    max_order_size=max_order_size,
    mode="paper",
)
strategy_parameters = {
    **default_parameters(strategy_id),
    "notional": float(notional),
}
if strategy_id == "moving_average":
    strategy_parameters["window"] = float(lookback)
elif strategy_id == "jit_liquidity":
    strategy_parameters["vol_window"] = float(lookback)
    strategy_parameters["vol_mult"] = float(vol_mult)
    strategy_parameters["hold_bars"] = float(hold_bars)
elif strategy_id == "quiet_burst":
    strategy_parameters["quiet_window"] = float(lookback)
    strategy_parameters["burst_mult"] = float(burst_mult)
    strategy_parameters["mom_lookback"] = float(mom_lookback)
    strategy_parameters["hold_bars"] = float(hold_bars)
elif strategy_id == "ensemble":
    strategy_parameters["w_momentum"] = float(w_momentum)
    strategy_parameters["w_reversal"] = float(w_reversal)
    strategy_parameters["w_quiet_burst"] = float(w_quiet_burst)
    strategy_parameters["mom_lookback"] = float(lookback)
    strategy_parameters["burst_mult"] = float(burst_mult)
    strategy_parameters["hold_bars"] = float(hold_bars)
else:
    strategy_parameters["lookback"] = float(lookback)

profile_config = {
    "symbol": symbol,
    "timeframe": timeframe,
    "strategy_id": strategy_id,
    "lookback": lookback,
    "position_notional": notional,
    "max_position": max_position,
    "max_order_size": max_order_size,
    "max_order_notional": max_order_notional,
    "max_daily_loss": max_daily_loss,
    "max_drawdown": max_drawdown_pct / 100,
    "max_orders_per_day": max_orders_per_day,
}

with st.sidebar:
    if st.button("Save strategy profile", use_container_width=True):
        store.save_strategy_profile(
            profile_id=profile_id,
            broker_id=broker_id,
            strategy_id=strategy_id,
            enabled=profile_enabled,
            config=profile_config,
        )
        st.success("Profile saved")
    if st.button("Save risk limits", use_container_width=True):
        store.set_risk_limits(
            f"strategy:{profile_id}",
            {
                "max_position": max_position,
                "max_order_size": max_order_size,
                "max_order_notional": max_order_notional,
                "max_position_notional": notional,
                "max_daily_loss": max_daily_loss,
                "max_drawdown": max_drawdown_pct / 100,
                "max_orders_per_day": max_orders_per_day,
            },
        )
        st.success("Risk limits saved")
    flatten_confirmation = st.text_input("Type FLATTEN to exit paper position")
    if st.button(
        "Flatten paper position",
        use_container_width=True,
        disabled=flatten_confirmation != "FLATTEN" or broker_id != "crypto_paper",
    ):
        try:
            result = flatten_paper_position(
                replace(config, state_path=f"data/paper_{profile_id}.json"),
                store=store,
                strategy_instance_id=profile_id,
            )
            st.success(result["status"])
        except Exception as exc:
            st.error(f"Flatten failed: {exc}")

overview, strategies_tab, brokers_tab, risk_tab, runs_tab = st.tabs(
    ["Overview", "Strategies", "Brokers", "Risk & controls", "Runs & audit"]
)

with overview:
    history = pd.DataFrame(store.equity_history())
    if history.empty:
        st.info("No portfolio snapshots yet. Run one paper cycle below.")
    else:
        history["created_at"] = pd.to_datetime(history["created_at"])
        latest = history.iloc[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Equity", f"${latest.equity:,.2f}")
        c2.metric("Cash", f"${latest.cash:,.2f}")
        c3.metric("Position", f"{latest.position_qty:.6f} {latest.symbol.split('/')[0]}")
        c4.metric("Mark", f"${latest.mark_price:,.2f}")
        st.plotly_chart(
            px.line(history, x="created_at", y="equity", color="strategy_id", title="Portfolio equity"),
            use_container_width=True,
        )
        peak = history.groupby("strategy_id")["equity"].cummax()
        history["drawdown_pct"] = (history["equity"] / peak - 1) * 100
        st.plotly_chart(
            px.area(history, x="created_at", y="drawdown_pct", color="strategy_id", title="Drawdown (%)"),
            use_container_width=True,
        )

    if st.button(
        "Run one paper cycle",
        type="primary",
        disabled=not profile_enabled,
    ):
        with st.spinner("Fetching data, calculating strategy, applying risk checks..."):
            try:
                result = run_broker_cycle(
                    broker_id,
                    RunConfig(
                        strategy=StrategyConfig(
                            instance_id=profile_id,
                            strategy_id=strategy_id,
                            enabled=profile_enabled,
                            parameters=strategy_parameters,
                        ),
                        broker=BrokerProfile(
                            profile_id=profile_id,
                            broker_id=broker_id,
                            mode="paper",
                            symbol=symbol,
                            timeframe=timeframe,
                            initial_cash=config.paper_cash,
                            fee_bps=config.fee_bps,
                            slippage_bps=config.slippage_bps,
                        ),
                        risk_limits={
                            "max_position": max_position,
                            "max_order_size": max_order_size,
                        },
                    ),
                    settings=config,
                    store=store,
                )
                st.session_state["last_result"] = result
            except Exception as exc:
                st.error(f"Cycle failed safely: {exc}")
            else:
                if result.get("status") == "blocked":
                    st.warning("Cycle blocked by server-side controls.")
                else:
                    st.success("Paper cycle completed.")
                st.json(result)

with strategies_tab:
    st.subheader("Strategy catalog")
    for sid, description in available_strategies().items():
        with st.expander(sid, expanded=(sid == strategy_id)):
            st.write(description)
            st.caption("See docs/STRATEGIES.md for full rules and parameters.")
    st.subheader("Backtest a strategy configuration")
    saved_profiles = store.strategy_profiles()
    if saved_profiles:
        st.caption("Saved strategy profiles")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "profile": item["profile_id"],
                        "strategy": item["strategy_id"],
                        "broker": item["broker_id"],
                        "enabled": item["enabled"],
                        "parameters": item["config"],
                    }
                    for item in saved_profiles
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    bars = st.slider("Historical bars", min_value=100, max_value=1000, value=500, step=100)
    if st.button("Run strategy backtest"):
        with st.spinner("Fetching public candles and running simulation..."):
            try:
                exchange = make_exchange(config.exchange_id)
                ohlcv = fetch_ohlcv(exchange, symbol, timeframe=timeframe, limit=bars)
                closes = ohlcv["close"].astype(float)
                volume = ohlcv["volume"].astype(float)
                result = run_strategy_backtest(
                    closes,
                    strategy_id=strategy_id,
                    parameters=strategy_parameters,
                    starting_cash=config.paper_cash,
                    fee_bps=config.fee_bps,
                    slippage_bps=config.slippage_bps,
                    symbol=symbol,
                    volume=volume,
                )
                st.metric("Return", f"{result.total_return_pct:.2f}%")
                st.caption(
                    f"{strategy_id} · Fills: {result.fills} · Fees: ${result.fees_paid:.2f}"
                )
                curve = result.equity_curve.rename_axis("time").reset_index()
                store.save_backtest(
                    strategy_instance_id=profile_id,
                    broker_id=broker_id,
                    symbol=symbol,
                    parameters=profile_config,
                    summary={
                        "final_equity": result.final_equity,
                        "total_return_pct": result.total_return_pct,
                        "fills": result.fills,
                        "fees_paid": result.fees_paid,
                    },
                    equity_curve=[
                        {"time": str(row.time), "equity": float(row.equity)}
                        for row in curve.itertuples(index=False)
                    ],
                )
                st.plotly_chart(
                    px.line(
                        curve,
                        x="time",
                        y="equity",
                        title=f"Backtest equity · {strategy_id}",
                    ),
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"Backtest failed: {exc}")

    st.subheader("Strategies + weighted ensemble")
    st.caption(
        "Compares momentum / reversal / quiet_burst / JIT and searches ensemble weights "
        "(course-style combination)."
    )
    comparison_name = st.text_input("Comparison save name", value=f"{symbol.replace('/', '_')}_{timeframe}")
    saved_comps = store.list_comparisons()
    if saved_comps:
        load_name = st.selectbox(
            "Load saved comparison",
            options=[""] + [c["name"] for c in saved_comps],
            format_func=lambda n: "(none)" if not n else n,
        )
        if load_name and st.button("Load comparison"):
            loaded = store.load_comparison(load_name)
            st.session_state["loaded_comparison"] = loaded
            st.success(f"Loaded {load_name}")
        if "loaded_comparison" in st.session_state:
            loaded = st.session_state["loaded_comparison"]
            st.write(
                f"Saved at {loaded.get('saved_at')} · {loaded.get('symbol')} · "
                f"{loaded.get('timeframe')}"
            )
            if "metrics" in loaded:
                st.dataframe(pd.DataFrame(loaded["metrics"]), use_container_width=True)
            if "best_weights" in loaded:
                st.write("Best weights", loaded["best_weights"])
            if "equity_long" in loaded:
                st.plotly_chart(
                    px.line(
                        pd.DataFrame(loaded["equity_long"]),
                        x="time",
                        y="equity",
                        color="strategy",
                        title=f"Saved comparison · {loaded.get('name')}",
                    ),
                    use_container_width=True,
                )

    if st.button("Compare performance + ensemble weights"):
        with st.spinner("Fetching data and running unconstrained backtests..."):
            try:
                exchange = make_exchange(config.exchange_id)
                ohlcv = fetch_ohlcv(exchange, symbol, timeframe=timeframe, limit=bars)
                closes = ohlcv["close"].astype(float)
                volume = ohlcv["volume"].astype(float)
                components = build_component_signals(closes, volume)
                table, frames = strategy_performance_table(
                    closes,
                    components,
                    cost_bps=float(config.fee_bps + config.slippage_bps),
                )
                st.write("Component performance (20bps-style costs from fee+slippage)")
                st.dataframe(table, use_container_width=True)

                search = ensemble_weight_search(
                    closes,
                    components,
                    include=("momentum", "quiet_burst", "reversal"),
                    cost_bps=float(config.fee_bps + config.slippage_bps),
                )
                best = search.iloc[0]
                best_w = {
                    "momentum": float(best["w_momentum"]),
                    "quiet_burst": float(best["w_quiet_burst"]),
                    "reversal": float(best["w_reversal"]),
                }
                st.write("Best grid weights", best_w)
                st.dataframe(search.head(8), use_container_width=True, hide_index=True)

                ens_signal = combine_signals(
                    {
                        "momentum": components["momentum"],
                        "quiet_burst": components["quiet_burst"],
                        "reversal": components["reversal"],
                    },
                    weights=best_w,
                )
                ens_bt, ens_rep = unconstrained_backtest(
                    closes,
                    ens_signal,
                    cost_bps=float(config.fee_bps + config.slippage_bps),
                )
                st.write(report_to_series("ensemble_best_grid", ens_rep))

                eq = pd.DataFrame(
                    {
                        name: frames[name]["equity"]
                        for name in ("momentum", "quiet_burst", "reversal", "jit_fade")
                        if name in frames
                    }
                )
                eq["ensemble_best_grid"] = ens_bt["equity"]
                eq["buy_hold"] = closes / float(closes.iloc[0])
                eq = eq.reset_index().rename(columns={"index": "time", "timestamp": "time"})
                if "time" not in eq.columns:
                    eq = eq.rename(columns={eq.columns[0]: "time"})
                long = eq.melt(id_vars="time", var_name="strategy", value_name="equity")
                st.plotly_chart(
                    px.line(
                        long,
                        x="time",
                        y="equity",
                        color="strategy",
                        title=f"Strategy & ensemble equity · {symbol}",
                    ),
                    use_container_width=True,
                )
                heat = search.pivot_table(
                    index="w_momentum",
                    columns="w_quiet_burst",
                    values="sharpe",
                    aggfunc="mean",
                )
                st.plotly_chart(
                    px.imshow(
                        heat,
                        color_continuous_scale="RdYlGn",
                        origin="lower",
                        title="Ensemble Sharpe heatmap · w_momentum × w_quiet_burst",
                        aspect="auto",
                    ),
                    use_container_width=True,
                )
                metrics_records = table.reset_index().to_dict(orient="records")
                metrics_records.append(
                    {"index": "ensemble_best_grid", **report_to_series("ensemble_best_grid", ens_rep).to_dict()}
                )
                # normalize first column name
                for row in metrics_records:
                    if "index" in row and "strategy" not in row:
                        row["strategy"] = row.pop("index")
                path = store.save_comparison(
                    comparison_name,
                    {
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "cost_bps": float(config.fee_bps + config.slippage_bps),
                        "best_weights": best_w,
                        "metrics": metrics_records,
                        "weight_search_top": search.head(8).to_dict(orient="records"),
                        "equity_long": [
                            {
                                "time": str(r.time),
                                "strategy": r.strategy,
                                "equity": float(r.equity),
                            }
                            for r in long.itertuples(index=False)
                        ],
                    },
                )
                st.success(f"Comparison saved → {path}")
            except Exception as exc:
                st.error(f"Ensemble comparison failed: {exc}")

with brokers_tab:
    st.subheader("Broker profiles")
    for profile in available_brokers().values():
        with st.container(border=True):
            st.markdown(f"**{profile.label}**")
            st.write(profile.description)
            if profile.requires_local_terminal:
                st.info(
                    "Paper execution enabled via TWS/IB Gateway. "
                    "Live ports 7496/4001 are refused."
                )
                if st.button(f"Probe {profile.broker_id}", key=f"probe_{profile.broker_id}"):
                    from trading.brokers import ADAPTERS

                    health = ADAPTERS[profile.broker_id].health()
                    if health.get("status") == "ready":
                        st.success(health.get("detail", "ready"))
                    else:
                        st.warning(health.get("detail", health.get("status")))
            else:
                st.success("Public data + local paper fills available.")

with risk_tab:
    st.subheader("Server-side risk gate")
    state = store.get_controls()
    st.json(state)
    st.warning(
        "The dashboard cannot bypass these controls: every cycle reloads them "
        "from SQLite before risk approval or execution."
    )
    st.write(
        {
            "max_position": max_position,
            "max_order_size": max_order_size,
            "paper_only": state["paper_only"],
            "global_kill_switch": state["kill_switch"],
        }
    )
    st.subheader("Recent alerts")
    from trading.alerts import recent_alerts

    alerts = recent_alerts(30)
    if alerts:
        st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)
    else:
        st.info("No alerts yet. Kill switch / daily loss / drawdown events are logged here.")
    st.caption("Optional webhook: set ALERT_WEBHOOK_URL in .env")

with runs_tab:
    st.subheader("Backtest history")
    tests = store.backtest_runs()
    if tests:
        runs = pd.DataFrame(
            [
                {
                    "created_at": run["created_at"],
                    "strategy": run["strategy_instance_id"],
                    "broker": run["broker_id"],
                    "symbol": run["symbol"],
                    "return_pct": run["summary"]["total_return_pct"],
                    "fills": run["summary"]["fills"],
                }
                for run in tests
            ]
        )
        st.dataframe(runs, use_container_width=True, hide_index=True)
    else:
        st.info("No stored backtests yet.")
    st.subheader("Audit log")
    events = store.recent_audit()
    if events:
        audit = pd.DataFrame(events)
        st.dataframe(
            audit[["created_at", "event_type", "scope", "payload"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No audit events yet.")
