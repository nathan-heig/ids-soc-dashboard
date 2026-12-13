"""State of the console, in SOC_STATE_DIR:

    windows/<day>.parquet   flows received on a day, with the model
                            features and the prediction of the API
    labels/<day>.parquet    labels of a day, sent one day later
                            (flow_id, label, family)
    soc.db (SQLite)         analyst decisions, labelled days and the
                            monitoring results of each window
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    flow_id INTEGER PRIMARY KEY,
    day TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('confirmed', 'false_positive')),
    decided_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS labelled_days (
    day TEXT PRIMARY KEY,
    labelled_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS monitoring (
    day TEXT PRIMARY KEY,
    result TEXT NOT NULL
);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:

    def __init__(self, state_dir):
        self.root = Path(state_dir)
        self.windows_dir = self.root / "windows"
        self.windows_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir = self.root / "labels"
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "soc.db", check_same_thread=False)
        self.db.executescript(SCHEMA)

    # Replayed windows (one per day)

    def save_window(self, day, flows: pd.DataFrame):
        flows.to_parquet(self.windows_dir / f"{day}.parquet", index=False)

    def window(self, day) -> pd.DataFrame:
        return pd.read_parquet(self.windows_dir / f"{day}.parquet")

    def save_labels(self, day, labels: pd.DataFrame):
        labels.to_parquet(self.labels_dir / f"{day}.parquet", index=False)

    def labels(self, day):
        path = self.labels_dir / f"{day}.parquet"
        return pd.read_parquet(path) if path.exists() else None

    def days(self):
        """Replayed days, in order."""
        return sorted(p.stem for p in self.windows_dir.glob("*.parquet"))

    def previous_day(self, day):
        earlier = [d for d in self.days() if d < day]
        return earlier[-1] if earlier else None

    # Analyst decisions on alerts

    def decide(self, flow_id, day, status):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO decisions VALUES (?, ?, ?, ?)",
                (int(flow_id), day, status, now()),
            )

    def decisions(self, day=None) -> pd.DataFrame:
        query, args = "SELECT flow_id, day, status, decided_at FROM decisions", ()
        if day is not None:
            query, args = query + " WHERE day = ?", (day,)
        return pd.read_sql_query(query, self.db, params=args)

    # Labelled days (labels released by the SOC)

    def mark_labelled(self, day):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO labelled_days VALUES (?, ?)", (day, now()))

    def labelled_days(self):
        rows = self.db.execute("SELECT day FROM labelled_days ORDER BY day").fetchall()
        return [r[0] for r in rows]

    # Monitoring results, one row per window

    def save_monitoring(self, day, result: dict):
        current = self.monitoring_of(day) or {}
        current.update(result)
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO monitoring VALUES (?, ?)",
                (day, json.dumps(current)),
            )

    def monitoring_of(self, day):
        row = self.db.execute("SELECT result FROM monitoring WHERE day = ?", (day,)).fetchone()
        return json.loads(row[0]) if row else None

    def monitoring(self) -> pd.DataFrame:
        rows = self.db.execute("SELECT day, result FROM monitoring ORDER BY day").fetchall()
        return pd.DataFrame([{"day": d, **json.loads(r)} for d, r in rows])

    def reset(self):
        """Forget everything (new replay)."""
        for path in [*self.windows_dir.glob("*.parquet"), *self.labels_dir.glob("*.parquet")]:
            path.unlink()
        with self.db:
            for table in ("decisions", "labelled_days", "monitoring"):
                self.db.execute(f"DELETE FROM {table}")
