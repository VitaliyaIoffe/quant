"""Lightweight alerting for control-plane events (kill switch, loss limits)."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Alert:
    severity: str  # info | warning | critical
    event: str
    scope: str
    message: str
    payload: dict[str, Any]


def _alerts_log_path() -> Path:
    return Path(os.getenv("ALERTS_LOG_PATH", "data/alerts.log"))


def _webhook_url() -> str | None:
    url = os.getenv("ALERT_WEBHOOK_URL", "").strip()
    return url or None


def emit_alert(
    *,
    event: str,
    message: str,
    scope: str = "global",
    severity: str = "warning",
    payload: dict[str, Any] | None = None,
) -> Alert:
    """
    Persist an alert locally and optionally POST JSON to ALERT_WEBHOOK_URL.

    Never raises to callers — alerting must not break the trading path.
    """
    alert = Alert(
        severity=severity,
        event=event,
        scope=scope,
        message=message,
        payload=payload or {},
    )
    record = {
        "ts": datetime.now(UTC).isoformat(),
        "severity": alert.severity,
        "event": alert.event,
        "scope": alert.scope,
        "message": alert.message,
        "payload": alert.payload,
    }
    try:
        path = _alerts_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except Exception:
        pass

    url = _webhook_url()
    if url:
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(record, default=str).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=3)
        except Exception:
            pass
    return alert


def recent_alerts(limit: int = 50, path: str | Path | None = None) -> list[dict[str, Any]]:
    log_path = Path(path) if path else _alerts_log_path()
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").splitlines()
    out: list[dict[str, Any]] = []
    for line in reversed(lines[-limit:]):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
