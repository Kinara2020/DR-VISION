import sqlite3
from datetime import datetime

def init_db():
    conn = sqlite3.connect("retinal.db")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            filename   TEXT,
            label      TEXT,
            severity   TEXT,
            confidence REAL,
            timestamp  TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_prediction(filename, label, severity, confidence):
    conn = sqlite3.connect("retinal.db")
    conn.execute(
        "INSERT INTO predictions VALUES (NULL,?,?,?,?,?)",
        (filename, label, severity, confidence,
        datetime.now().isoformat())
    )
    conn.commit()
    conn.close()

def get_history(limit=20):
    conn = sqlite3.connect("retinal.db")
    rows = conn.execute(
        """SELECT filename, label, severity, confidence, timestamp
          FROM predictions ORDER BY id DESC LIMIT ?""",
        (limit,)
    ).fetchall()
    conn.close()
    return [
        {"filename": r[0], "label": r[1], "severity": r[2],
        "confidence": r[3], "timestamp": r[4]}
        for r in rows
    ]