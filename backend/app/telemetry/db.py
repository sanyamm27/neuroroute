"""SQLite connection and schema initialization for telemetry storage."""

import sqlite3
from pathlib import Path
from typing import Optional, Union

from app.config import settings

_TRACES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS traces (
    query_id TEXT NOT NULL,
    pipeline_name TEXT NOT NULL,
    predicted_tier TEXT,
    final_confidence REAL,
    total_cost REAL NOT NULL,
    total_latency_ms REAL NOT NULL,
    correct INTEGER,
    created_at TEXT NOT NULL,
    trace_json TEXT NOT NULL,
    PRIMARY KEY (query_id, pipeline_name)
);
"""

_STEP_RESULTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS step_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id TEXT NOT NULL,
    pipeline_name TEXT NOT NULL,
    step_id TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    component TEXT NOT NULL,
    type TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost REAL NOT NULL,
    error TEXT
);
"""

_STEP_RESULTS_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_step_results_query_pipeline
ON step_results (query_id, pipeline_name);
"""


def _resolve_path(path: Optional[Union[str, Path]]) -> Path:
    """Return the resolved database path, defaulting to settings.db_path."""
    return Path(path) if path is not None else settings.db_path


def get_connection(path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    """Open a SQLite connection with row access by column name."""
    db_path = _resolve_path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(path: Optional[Union[str, Path]] = None) -> Path:
    """Create telemetry tables and indexes if they do not already exist."""
    db_path = _resolve_path(path)
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(_TRACES_TABLE_SQL)
            conn.execute(_STEP_RESULTS_TABLE_SQL)
            conn.execute(_STEP_RESULTS_INDEX_SQL)
    finally:
        conn.close()
    return db_path
