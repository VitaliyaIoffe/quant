"""SQLite persistence for controls, audit events, and portfolio snapshots."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class TradingStore:
    """Small, local control-plane database. Never stores broker secrets."""

    def __init__(self, path: str | Path = "data/trading.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.profiles_dir = self.path.parent / "profiles"
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS controls (
                    scope TEXT PRIMARY KEY,
                    kill_switch INTEGER NOT NULL DEFAULT 0,
                    paper_only INTEGER NOT NULL DEFAULT 1,
                    mode TEXT NOT NULL DEFAULT 'paper',
                    reason TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    broker TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    position_qty REAL NOT NULL,
                    mark_price REAL NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS strategy_profiles (
                    profile_id TEXT PRIMARY KEY,
                    broker_id TEXT NOT NULL,
                    strategy_id TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    config_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS risk_limits (
                    scope TEXT PRIMARY KEY,
                    limits_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS backtest_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    strategy_instance_id TEXT NOT NULL,
                    broker_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    parameters_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    equity_curve_json TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO controls
                    (scope, kill_switch, paper_only, mode, reason, updated_at)
                VALUES ('global', 0, 1, 'paper', '', ?)
                """,
                (utc_now(),),
            )

    def get_controls(self, scope: str = "global") -> dict[str, Any]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM controls WHERE scope = ?", (scope,)
            ).fetchone()
        if row is None:
            return {
                "scope": scope,
                "kill_switch": False,
                "paper_only": True,
                "mode": "paper",
                "reason": "",
                "updated_at": "",
            }
        data = dict(row)
        data["kill_switch"] = bool(data["kill_switch"])
        data["paper_only"] = bool(data["paper_only"])
        return data

    def update_controls(
        self,
        *,
        scope: str = "global",
        kill_switch: bool | None = None,
        paper_only: bool | None = None,
        mode: str | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        current = self.get_controls(scope)
        updated = {
            "kill_switch": current["kill_switch"] if kill_switch is None else kill_switch,
            "paper_only": current["paper_only"] if paper_only is None else paper_only,
            "mode": current["mode"] if mode is None else mode,
            "reason": reason or current["reason"],
            "updated_at": utc_now(),
        }
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO controls
                    (scope, kill_switch, paper_only, mode, reason, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope) DO UPDATE SET
                    kill_switch=excluded.kill_switch,
                    paper_only=excluded.paper_only,
                    mode=excluded.mode,
                    reason=excluded.reason,
                    updated_at=excluded.updated_at
                """,
                (
                    scope,
                    int(updated["kill_switch"]),
                    int(updated["paper_only"]),
                    updated["mode"],
                    updated["reason"],
                    updated["updated_at"],
                ),
            )
        self.audit(
            "controls_updated",
            scope,
            {"scope": scope, **updated},
        )
        return self.get_controls(scope)

    def audit(self, event_type: str, scope: str, payload: dict[str, Any]) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO audit_events (created_at, event_type, scope, payload_json)
                VALUES (?, ?, ?, ?)
                """,
                (utc_now(), event_type, scope, json.dumps(payload, default=str)),
            )

    def recent_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {
                **dict(row),
                "payload": json.loads(row["payload_json"]),
            }
            for row in rows
        ]

    def snapshot(
        self,
        *,
        broker: str,
        strategy_id: str,
        symbol: str,
        equity: float,
        cash: float,
        position_qty: float,
        mark_price: float,
        payload: dict[str, Any],
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_snapshots
                (created_at, broker, strategy_id, symbol, equity, cash, position_qty,
                 mark_price, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now(),
                    broker,
                    strategy_id,
                    symbol,
                    equity,
                    cash,
                    position_qty,
                    mark_price,
                    json.dumps(payload, default=str),
                ),
            )

    def save_strategy_profile(
        self,
        *,
        profile_id: str,
        broker_id: str,
        strategy_id: str,
        enabled: bool,
        config: dict[str, Any],
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO strategy_profiles
                    (profile_id, broker_id, strategy_id, enabled, config_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    broker_id=excluded.broker_id,
                    strategy_id=excluded.strategy_id,
                    enabled=excluded.enabled,
                    config_json=excluded.config_json,
                    updated_at=excluded.updated_at
                """,
                (
                    profile_id,
                    broker_id,
                    strategy_id,
                    int(enabled),
                    json.dumps(config),
                    utc_now(),
                ),
            )
        self.audit("strategy_profile_saved", profile_id, config)
        # Human-reviewable, secret-free profile copy for source-control-friendly edits.
        profile_path = self.profiles_dir / f"{profile_id}.json"
        profile_path.write_text(
            json.dumps(
                {
                    "profile_id": profile_id,
                    "broker_id": broker_id,
                    "strategy_id": strategy_id,
                    "enabled": enabled,
                    "config": config,
                },
                indent=2,
            )
        )

    def strategy_profiles(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM strategy_profiles ORDER BY profile_id"
            ).fetchall()
        return [
            {
                **dict(row),
                "enabled": bool(row["enabled"]),
                "config": json.loads(row["config_json"]),
            }
            for row in rows
        ]

    def set_risk_limits(self, scope: str, limits: dict[str, float]) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO risk_limits (scope, limits_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(scope) DO UPDATE SET
                    limits_json=excluded.limits_json,
                    updated_at=excluded.updated_at
                """,
                (scope, json.dumps(limits), utc_now()),
            )
        self.audit("risk_limits_updated", scope, limits)

    def get_risk_limits(self, scope: str) -> dict[str, float]:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT limits_json FROM risk_limits WHERE scope = ?", (scope,)
            ).fetchone()
        return {} if row is None else {k: float(v) for k, v in json.loads(row[0]).items()}

    def orders_today(self, scope: str) -> int:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) FROM audit_events
                WHERE scope = ? AND event_type = 'order_filled'
                  AND substr(created_at, 1, 10) = substr(?, 1, 10)
                """,
                (scope, utc_now()),
            ).fetchone()
        return int(row[0])

    def save_backtest(
        self,
        *,
        strategy_instance_id: str,
        broker_id: str,
        symbol: str,
        parameters: dict[str, Any],
        summary: dict[str, Any],
        equity_curve: list[dict[str, Any]],
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO backtest_runs
                (created_at, strategy_instance_id, broker_id, symbol, parameters_json,
                 summary_json, equity_curve_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now(),
                    strategy_instance_id,
                    broker_id,
                    symbol,
                    json.dumps(parameters, default=str),
                    json.dumps(summary, default=str),
                    json.dumps(equity_curve, default=str),
                ),
            )

    def backtest_runs(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM backtest_runs ORDER BY id DESC").fetchall()
        return [
            {
                **dict(row),
                "parameters": json.loads(row["parameters_json"]),
                "summary": json.loads(row["summary_json"]),
                "equity_curve": json.loads(row["equity_curve_json"]),
            }
            for row in rows
        ]

    def equity_history(
        self, broker: str | None = None, strategy_id: str | None = None
    ) -> list[dict[str, Any]]:
        clauses, values = [], []
        if broker:
            clauses.append("broker = ?")
            values.append(broker)
        if strategy_id:
            clauses.append("strategy_id = ?")
            values.append(strategy_id)
        query = "SELECT * FROM portfolio_snapshots"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id"
        with self._connection() as conn:
            return [dict(row) for row in conn.execute(query, values).fetchall()]

    def comparisons_dir(self) -> Path:
        path = self.path.parent / "comparisons"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_comparison(self, name: str, payload: dict[str, Any]) -> Path:
        """Save a side-by-side strategy comparison snapshot as JSON."""
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name).strip("_")
        if not safe:
            raise ValueError("comparison name is empty")
        out = self.comparisons_dir() / f"{safe}.json"
        record = {"name": safe, "saved_at": utc_now(), **payload}
        out.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        self.audit("comparison_saved", f"comparison:{safe}", {"path": str(out)})
        return out

    def list_comparisons(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for path in sorted(self.comparisons_dir().glob("*.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            rows.append(
                {
                    "name": data.get("name", path.stem),
                    "saved_at": data.get("saved_at", ""),
                    "symbol": data.get("symbol", ""),
                    "timeframe": data.get("timeframe", ""),
                    "path": str(path),
                }
            )
        return rows

    def load_comparison(self, name: str) -> dict[str, Any]:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name).strip("_")
        path = self.comparisons_dir() / f"{safe}.json"
        if not path.exists():
            raise FileNotFoundError(f"No comparison named {safe}")
        return json.loads(path.read_text(encoding="utf-8"))

    def portfolio_risk_stats(self, strategy_id: str) -> dict[str, float]:
        rows = self.equity_history(strategy_id=strategy_id)
        if not rows:
            return {"day_start_equity": 0.0, "peak_equity": 0.0}
        today = utc_now()[:10]
        today_rows = [row for row in rows if row["created_at"][:10] == today]
        return {
            "day_start_equity": float((today_rows or rows)[0]["equity"]),
            "peak_equity": max(float(row["equity"]) for row in rows),
        }
