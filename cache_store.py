import os
import sqlite3
from contextlib import contextmanager
from typing import Optional
from config import SETTINGS

def _ensure_dir():
    os.makedirs(os.path.dirname(SETTINGS.DB_PATH), exist_ok=True)

@contextmanager
def get_conn():
    _ensure_dir()
    conn = sqlite3.connect(SETTINGS.DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    try:
        yield conn
    finally:
        conn.close()

def init_db():
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS sentiment_results (
            item_hash TEXT PRIMARY KEY,
            ticker TEXT,
            url TEXT,
            published_at TEXT,
            json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS fetch_log (
            cache_key TEXT PRIMARY KEY,
            fetched_at TEXT NOT NULL
        )
        """)
        conn.commit()

def get_sentiment(item_hash: str) -> Optional[str]:
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT json FROM sentiment_results WHERE item_hash=?", (item_hash,))
        row = cur.fetchone()
        return row[0] if row else None

def upsert_sentiment(item_hash: str, ticker: str, url: str, published_at: str, json_str: str, created_at: str):
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
        INSERT OR REPLACE INTO sentiment_results
        (item_hash, ticker, url, published_at, json, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (item_hash, ticker, url, published_at, json_str, created_at))
        conn.commit()

def get_last_fetch(cache_key: str) -> Optional[str]:
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT fetched_at FROM fetch_log WHERE cache_key=?", (cache_key,))
        row = cur.fetchone()
        return row[0] if row else None

def upsert_fetch(cache_key: str, fetched_at: str):
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("""
        INSERT OR REPLACE INTO fetch_log (cache_key, fetched_at)
        VALUES (?, ?)
        """, (cache_key, fetched_at))
        conn.commit()
