#!/usr/bin/env python3
"""Paper cycle for a chosen research strategy (momentum / reversal / MA)."""

from __future__ import annotations

import json
import os

from trading.crypto.bot import run_cycle
from trading.crypto.config import CryptoConfig
from trading.strategies import default_parameters


def main() -> None:
    cfg = CryptoConfig.from_env()
    strategy_id = os.getenv("STRATEGY_ID", "momentum")
    params = default_parameters(strategy_id)
    params["notional"] = float(os.getenv("POSITION_NOTIONAL", params["notional"]))
    if "lookback" in params:
        params["lookback"] = float(os.getenv("LOOKBACK", params["lookback"]))
    if "window" in params:
        params["window"] = float(os.getenv("MA_WINDOW", params["window"]))

    result = run_cycle(
        cfg,
        strategy_id=strategy_id,
        strategy_parameters=params,
        strategy_instance_id=os.getenv("STRATEGY_INSTANCE_ID", f"{strategy_id}_cli"),
    )
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
