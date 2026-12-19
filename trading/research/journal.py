"""Research journal: log ideas, then every backtest run against them.

Two tables in ``data/research_journal.db``:

* ``ideas``       one row per hypothesis, with a status that moves through
                  idea -> testing -> promising / rejected -> paper -> live
* ``experiments`` one row per backtest: parameters, data window, costs,
                  scorecard metrics, gate results, git commit. Each run's
                  equity curve is saved as CSV under ``data/journal/<id>/``.

Every run is logged, including failures: the count of runs per idea is the
``n_trials`` that the Deflated Sharpe gate uses. Log through
:meth:`Journal.log_run`, which scores and grades the returns for you.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from trading.research.metrics import all_hard_gates_pass, evaluate_gates, scorecard

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "data" / "research_journal.db"
DEFAULT_ARTIFACTS = ROOT / "data" / "journal"

IDEA_STATUSES = ("idea", "testing", "promising", "rejected", "paper", "live")
# Which slice of history a run used. "holdout" is the locked final period:
# touch it once per idea, when you are done tuning.
SPLITS = ("in_sample", "walk_forward", "holdout", "paper", "twsq")
# Splits whose data played no part in choosing the parameters. "twsq" is an
# engine cross-check on the research dates, so it is NOT out-of-sample.
OOS_SPLITS = ("walk_forward", "holdout", "paper")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ideas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    title TEXT NOT NULL UNIQUE,
    hypothesis TEXT NOT NULL,
    rationale TEXT DEFAULT '',
    status TEXT NOT NULL DEFAULT 'idea',
    tags TEXT DEFAULT '',
    author TEXT DEFAULT '',
    notes TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idea_id INTEGER NOT NULL REFERENCES ideas(id),
    created_at TEXT NOT NULL,
    name TEXT NOT NULL,
    split TEXT NOT NULL,
    engine TEXT NOT NULL DEFAULT 'vectorized',
    params_json TEXT NOT NULL DEFAULT '{}',
    universe TEXT DEFAULT '',
    timeframe TEXT DEFAULT '',
    period_start TEXT,
    period_end TEXT,
    cost_model TEXT DEFAULT '',
    n_trials INTEGER NOT NULL DEFAULT 1,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    gates_json TEXT NOT NULL DEFAULT '{}',
    passed INTEGER NOT NULL DEFAULT 0,
    git_sha TEXT DEFAULT '',
    artifact_dir TEXT DEFAULT '',
    notes TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS ix_exp_idea ON experiments(idea_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        )
        sha = out.stdout.strip()
        if not sha:
            return "uncommitted"
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "trading", "scripts"],
            cwd=ROOT, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass
class LoggedRun:
    experiment_id: int
    metrics: dict
    gates: dict
    passed: bool


class Journal:
    def __init__(self, db_path: Path | str = DEFAULT_DB, artifacts_dir: Path | str = DEFAULT_ARTIFACTS):
        self.db_path = Path(db_path)
        self.artifacts_dir = Path(artifacts_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as con, con:
            con.executescript(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        return con

    # ---- ideas -----------------------------------------------------------
    def add_idea(
        self,
        title: str,
        hypothesis: str,
        *,
        rationale: str = "",
        tags: str = "",
        author: str = "",
        status: str = "idea",
    ) -> int:
        """Create an idea, or return the id of the one with this title."""
        if status not in IDEA_STATUSES:
            raise ValueError(f"status must be one of {IDEA_STATUSES}")
        existing = self.idea_id(title)
        if existing is not None:
            return existing
        ts = _now()
        with closing(self._conn()) as con, con:
            cur = con.execute(
                "INSERT INTO ideas (created_at, updated_at, title, hypothesis, rationale, status, tags, author)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (ts, ts, title, hypothesis, rationale, status, tags, author),
            )
            return int(cur.lastrowid)

    def idea_id(self, title: str) -> int | None:
        with closing(self._conn()) as con:
            row = con.execute("SELECT id FROM ideas WHERE title = ?", (title,)).fetchone()
        return int(row["id"]) if row else None

    def update_idea(self, idea_id: int, **fields) -> None:
        allowed = {"title", "hypothesis", "rationale", "status", "tags", "author", "notes"}
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"cannot update {bad}")
        if "status" in fields and fields["status"] not in IDEA_STATUSES:
            raise ValueError(f"status must be one of {IDEA_STATUSES}")
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        with closing(self._conn()) as con, con:
            con.execute(
                f"UPDATE ideas SET {cols}, updated_at = ? WHERE id = ?",
                (*fields.values(), _now(), idea_id),
            )

    def ideas(self) -> pd.DataFrame:
        q = """
        SELECT i.*, COUNT(e.id) AS n_runs,
               MAX(CASE WHEN e.split IN ('walk_forward', 'holdout', 'paper')
                   THEN json_extract(e.metrics_json, '$.sharpe') END) AS best_oos_sharpe,
               MAX(e.passed) AS any_passed
        FROM ideas i LEFT JOIN experiments e ON e.idea_id = i.id
        GROUP BY i.id ORDER BY i.updated_at DESC
        """
        with closing(self._conn()) as con:
            return pd.read_sql_query(q, con)

    # ---- experiments -----------------------------------------------------
    def n_runs(self, idea_id: int) -> int:
        with closing(self._conn()) as con:
            row = con.execute("SELECT COUNT(*) AS n FROM experiments WHERE idea_id = ?", (idea_id,)).fetchone()
        return int(row["n"])

    def log_run(
        self,
        idea_id: int,
        name: str,
        net_ret: pd.Series,
        *,
        periods_per_year: float,
        split: str,
        params: dict | None = None,
        gross_ret: pd.Series | None = None,
        turnover: pd.Series | None = None,
        benchmark_ret: pd.Series | None = None,
        engine: str = "vectorized",
        universe: str = "",
        timeframe: str = "",
        cost_model: str = "",
        n_trials: int | None = None,
        trial_sharpe_std: float | None = None,
        extra_metrics: dict | None = None,
        notes: str = "",
    ) -> LoggedRun:
        """Score ``net_ret``, grade it against the gates and store everything.

        ``n_trials`` defaults to the number of runs already logged for this
        idea plus this one, so grid searches pay for themselves in the DSR.
        """
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        trials = n_trials if n_trials is not None else self.n_runs(idea_id) + 1
        card = scorecard(
            net_ret,
            periods_per_year=periods_per_year,
            gross_ret=gross_ret,
            turnover=turnover,
            benchmark_ret=benchmark_ret,
            n_trials=trials,
            trial_sharpe_std=trial_sharpe_std,
        )
        if extra_metrics:
            card.update(extra_metrics)
        gates = evaluate_gates(card)
        passed = all_hard_gates_pass(gates)
        r = pd.Series(net_ret).dropna()
        start = str(r.index.min()) if len(r) else None
        end = str(r.index.max()) if len(r) else None

        with closing(self._conn()) as con, con:
            cur = con.execute(
                """INSERT INTO experiments (idea_id, created_at, name, split, engine, params_json,
                   universe, timeframe, period_start, period_end, cost_model, n_trials,
                   metrics_json, gates_json, passed, git_sha, notes)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    idea_id, _now(), name, split, engine,
                    json.dumps(params or {}, default=str, sort_keys=True),
                    universe, timeframe, start, end, cost_model, trials,
                    json.dumps(card, default=float), json.dumps(gates),
                    int(passed), _git_sha(), notes,
                ),
            )
            exp_id = int(cur.lastrowid)
            art = self.artifacts_dir / str(exp_id)
            art.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame({"net_ret": r})
            if gross_ret is not None:
                frame["gross_ret"] = pd.Series(gross_ret).reindex(frame.index)
            if benchmark_ret is not None:
                frame["benchmark_ret"] = pd.Series(benchmark_ret).reindex(frame.index)
            frame["equity"] = (1.0 + frame["net_ret"].fillna(0.0)).cumprod()
            frame.to_csv(art / "returns.csv", index_label="timestamp")
            con.execute(
                "UPDATE experiments SET artifact_dir = ? WHERE id = ?",
                (str(art.relative_to(ROOT) if art.is_relative_to(ROOT) else art), exp_id),
            )
            con.execute(
                "UPDATE ideas SET updated_at = ?, status = CASE WHEN status = 'idea' THEN 'testing' ELSE status END WHERE id = ?",
                (_now(), idea_id),
            )
        return LoggedRun(exp_id, card, gates, passed)

    def experiments(self, idea_id: int | None = None) -> pd.DataFrame:
        q = (
            "SELECT e.*, i.title AS idea_title FROM experiments e JOIN ideas i ON i.id = e.idea_id"
            + (" WHERE e.idea_id = ?" if idea_id is not None else "")
            + " ORDER BY e.id DESC"
        )
        with closing(self._conn()) as con:
            df = pd.read_sql_query(q, con, params=(idea_id,) if idea_id is not None else ())
        if df.empty:
            return df
        metrics = pd.json_normalize(df["metrics_json"].map(json.loads).tolist())
        keep = [c for c in ("sharpe", "sharpe_2x_cost", "dsr", "cagr", "max_drawdown",
                            "beta", "annual_turnover", "frac_positive_years") if c in metrics]
        return pd.concat([df.drop(columns=["metrics_json"]), metrics[keep]], axis=1)

    def experiment(self, exp_id: int) -> dict:
        with closing(self._conn()) as con:
            row = con.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
        if row is None:
            raise KeyError(exp_id)
        d = dict(row)
        d["params"] = json.loads(d.pop("params_json"))
        d["metrics"] = json.loads(d.pop("metrics_json"))
        d["gates"] = json.loads(d.pop("gates_json"))
        return d

    def returns(self, exp_id: int) -> pd.DataFrame:
        art = self.experiment(exp_id)["artifact_dir"]
        path = Path(art) if Path(art).is_absolute() else ROOT / art
        return pd.read_csv(path / "returns.csv", index_col=0, parse_dates=True)

    def add_note(self, exp_id: int, note: str) -> None:
        with closing(self._conn()) as con, con:
            con.execute("UPDATE experiments SET notes = ? WHERE id = ?", (note, exp_id))
