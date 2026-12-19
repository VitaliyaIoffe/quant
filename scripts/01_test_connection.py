#!/usr/bin/env python3
"""Stage 1: connect Python → TWS Paper (port 7497)."""

from __future__ import annotations

from ib_async import IB

from trading.config import IBConfig


def main() -> None:
    cfg = IBConfig.from_env()
    ib = IB()

    print(f"Connecting to {cfg.host}:{cfg.port} (clientId={cfg.client_id})...")
    ib.connect(cfg.host, cfg.port, clientId=cfg.client_id)

    print("Connected!")
    print("Accounts:", ib.managedAccounts())
    print("Server time:", ib.reqCurrentTime())

    ib.disconnect()
    print("Disconnected.")


if __name__ == "__main__":
    main()
