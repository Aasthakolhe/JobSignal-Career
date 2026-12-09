"""
auth/database.py
------------------
Handles all persistent storage for JobSignal:
  - User accounts (signup/login, password hashing)
  - User profile (field they work in, what they're looking for)
  - History of every Trust Score check they've run

Uses SQLite — a single local file (jobsignal.db), no server needed.
This file is imported by the app pages; you don't run it directly.
"""

import sqlite3
import bcrypt
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "jobsignal.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # lets us access columns by name
    return conn


def init_db():
    """Creates the tables if they don't already exist. Safe to call
    every time the app starts."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            field TEXT,
            looking_for TEXT,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            job_title TEXT,
            trust_score REAL,
            verdict TEXT,
            checked_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)

    conn.commit()
    conn.close()


# ---------------- User Auth ----------------

def create_user(username: str, password: str) -> tuple:
    """Returns (success: bool, message: str)"""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT id FROM users WHERE username = ?", (username,))
    if cur.fetchone():
        conn.close()
        return False, "Username already taken."

    password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
    cur.execute(
        "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
        (username, password_hash, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
    return True, "Account created."


def verify_user(username: str, password: str) -> tuple:
    """Returns (success: bool, user_id_or_None)"""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, password_hash FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()

    if row is None:
        return False, None
    if bcrypt.checkpw(password.encode(), row["password_hash"].encode()):
        return True, row["id"]
    return False, None


def update_profile(user_id: int, field: str, looking_for: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "UPDATE users SET field = ?, looking_for = ? WHERE id = ?",
        (field, looking_for, user_id),
    )
    conn.commit()
    conn.close()


def get_profile(user_id: int) -> dict:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT username, field, looking_for FROM users WHERE id = ?", (user_id,))
    row = cur.fetchone()
    conn.close()
    return dict(row) if row else {}


# ---------------- Trust Score Check History ----------------

def save_check(user_id: int, job_title: str, trust_score: float, verdict: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO checks (user_id, job_title, trust_score, verdict, checked_at) VALUES (?, ?, ?, ?, ?)",
        (user_id, job_title[:100], trust_score, verdict, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


def get_user_history(user_id: int) -> list:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT job_title, trust_score, verdict, checked_at FROM checks "
        "WHERE user_id = ? ORDER BY checked_at DESC",
        (user_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_user_stats(user_id: int) -> dict:
    """Returns the gamified stats: total checked, high-risk avoided, etc."""
    history = get_user_history(user_id)
    total = len(history)
    high_risk = sum(1 for h in history if h["verdict"] == "High Risk")
    closer_look = sum(1 for h in history if h["verdict"] == "Worth a Closer Look")
    genuine = sum(1 for h in history if h["verdict"] == "Likely Genuine")

    return {
        "total_checked": total,
        "high_risk_avoided": high_risk,
        "worth_a_look": closer_look,
        "likely_genuine": genuine,
    }
