import sqlite3
from datetime import datetime

def init_db(db_path="artifacts/predictions.db"):
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT,
            prob REAL,
            pred INTEGER
        )
    """)
    con.commit()
    con.close()

def log_prediction(prob, pred, db_path="artifacts/predictions.db"):
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.execute("INSERT INTO predictions (ts, prob, pred) VALUES (?, ?, ?)", (datetime.utcnow().isoformat(), float(prob), int(pred)))
    con.commit()
    con.close()
