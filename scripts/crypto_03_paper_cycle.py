#!/usr/bin/env python3
"""
One crypto trading cycle:

  live public prices → strategy → risk → paper (default) or live CCXT
"""

from __future__ import annotations

import json

from trading.crypto.bot import run_cycle
from trading.crypto.config import CryptoConfig


def main() -> None:
    cfg = CryptoConfig.from_env()
    if cfg.mode != "paper":
        print(
            "WARNING: CRYPTO_MODE is not paper. "
            "Use trade-only keys, never withdraw permissions."
        )
    result = run_cycle(cfg)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
