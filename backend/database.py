"""SQLite storage for the prediction history."""
import json
import sqlite3
from datetime import datetime

from .config import DB_PATH


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    """Create the table if it does not exist yet."""
    with _connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT, source TEXT, sku_id TEXT,
            probability REAL, risk_level TEXT, inputs TEXT)""")


def log_predictions(rows):
    """rows: list of (source, sku_id, probability, risk_level, inputs_dict)."""
    now = datetime.now().isoformat(timespec="seconds")
    with _connect() as con:
        con.executemany(
            "INSERT INTO predictions (created_at, source, sku_id, probability, risk_level, inputs) VALUES (?,?,?,?,?,?)",
            [(now, s, sku, p, lvl, json.dumps(inp, default=str)) for s, sku, p, lvl, inp in rows])


def get_history(limit=50):
    with _connect() as con:
        cur = con.execute(
            "SELECT created_at, source, sku_id, probability, risk_level FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(zip(["time", "source", "sku_id", "probability", "risk_level"], r)) for r in cur.fetchall()]