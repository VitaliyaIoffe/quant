#!/usr/bin/env python3
"""
Run one paper cycle for each configured strategy profile.

Intended for cron / launchd, e.g. every hour:

  cd /path/to/my-fund && .venv/bin/python scripts/crypto_08_paper_scheduler.py

Profiles are loaded from data/profiles/*.json when present; otherwise defaults
to momentum + ensemble paper profiles.
"""

from __future__ import annotations

import json
import traceback
from dataclasses import replace
from pathlib import Path

from trading.crypto.bot import run_cycle
from trading.crypto.config import CryptoConfig
from trading.store import TradingStore
from trading.strategies import default_parameters


DEFAULT_PROFILES = [
    {
        "profile_id": "momentum_btc_paper",
        "broker_id": "crypto_paper",
        "strategy_id": "momentum",
        "enabled": True,
        "config": {
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "lookback": 48,
            "position_notional": 1000,
        },
    },
    {
        "profile_id": "ensemble_btc_paper",
        "broker_id": "crypto_paper",
        "strategy_id": "ensemble",
        "enabled": True,
        "config": {
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "position_notional": 1000,
        },
    },
]


def _load_profiles() -> list[dict]:
    root = Path("data/profiles")
    if not root.exists():
        return DEFAULT_PROFILES
    files = sorted(root.glob("*.json"))
    if not files:
        return DEFAULT_PROFILES
    profiles = []
    for path in files:
        profiles.append(json.loads(path.read_text()))
    return profiles


def main() -> None:
    store = TradingStore()
    base = CryptoConfig.from_env()
    profiles = _load_profiles()
    print(f"Running {len(profiles)} paper profile(s)")

    for profile in profiles:
        if not profile.get("enabled", True):
            print(f"skip disabled: {profile.get('profile_id')}")
            continue
        if profile.get("broker_id", "crypto_paper") != "crypto_paper":
            print(f"skip non-crypto broker: {profile.get('profile_id')}")
            continue

        strategy_id = profile["strategy_id"]
        cfg_map = profile.get("config", {})
        params = default_parameters(strategy_id)
        params["notional"] = float(
            cfg_map.get("position_notional", params.get("notional", 1000))
        )
        if "lookback" in cfg_map:
            params["lookback"] = float(cfg_map["lookback"])
            params["mom_lookback"] = float(cfg_map["lookback"])
        if "window" in cfg_map:
            params["window"] = float(cfg_map["window"])
        for key in (
            "w_momentum",
            "w_reversal",
            "w_quiet_burst",
            "mom_lookback",
            "rev_lookback",
            "burst_mult",
            "hold_bars",
        ):
            if key in cfg_map:
                params[key] = float(cfg_map[key])

        settings = replace(
            base,
            symbol=str(cfg_map.get("symbol", base.symbol)),
            timeframe=str(cfg_map.get("timeframe", base.timeframe)),
            position_notional=float(params["notional"]),
            mode="paper",
            state_path=f"data/paper_{profile['profile_id']}.json",
        )

        try:
            result = run_cycle(
                settings,
                store=store,
                strategy_id=strategy_id,
                strategy_parameters=params,
                strategy_instance_id=profile["profile_id"],
                broker_profile_id=profile["profile_id"],
            )
            status = result.get("status") or result.get("signal")
            print(
                f"{profile['profile_id']}: status={status} "
                f"signal={result.get('signal')} delta={result.get('delta')}"
            )
        except Exception as exc:
            store.audit(
                "scheduler_error",
                f"strategy:{profile['profile_id']}",
                {"error": str(exc), "trace": traceback.format_exc()[-500:]},
            )
            print(f"{profile['profile_id']}: ERROR {exc}")


if __name__ == "__main__":
    main()
