"""SQLite storage for audit history (Python standard library only)."""
import hashlib
import hmac
import os
import re
import sqlite3
from datetime import datetime, timedelta

import pandas as pd

CATEGORY_ORDER = [
    "Missing Payments", "Unknown Records", "Salary Mismatches", "Duplicates",
    "Anomalies (IQR)", "ML Anomalies", "Data Quality Issues",
]

AUDIT_COLUMNS = [
    "hr_file", "finance_file", "hr_rows", "finance_rows", "invalid_rows",
    "missing", "unknown", "mismatches", "duplicates", "anomalies", "ml_flagged",
    "risk_score", "risk_level", "money_at_risk", "payroll", "filters",
    "ml_sensitivity", "fingerprint", "records_flagged", "records_audited", "user_id",
]

SCHEMA = """
CREATE TABLE IF NOT EXISTS audits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reference TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL,
    hr_file TEXT, finance_file TEXT,
    hr_rows INTEGER, finance_rows INTEGER, invalid_rows INTEGER,
    missing INTEGER, unknown INTEGER, mismatches INTEGER, duplicates INTEGER,
    anomalies INTEGER, ml_flagged INTEGER,
    risk_score INTEGER, risk_level TEXT,
    money_at_risk REAL, payroll REAL,
    filters TEXT, ml_sensitivity INTEGER,
    fingerprint TEXT NOT NULL UNIQUE,
    records_flagged INTEGER, records_audited INTEGER,
    user_id INTEGER
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    salt TEXT NOT NULL,
    iterations INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT
);
CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    audit_id INTEGER NOT NULL REFERENCES audits(id) ON DELETE CASCADE,
    category TEXT NOT NULL,
    employee_id TEXT, pay_period TEXT,
    expected_salary REAL, paid_amount REAL, ml_score REAL,
    reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_findings_audit ON findings(audit_id);
"""


def connect(path):
    """Open the database (creating it and its tables if needed)."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    # upgrade databases created by earlier versions
    existing = {r["name"] for r in conn.execute("PRAGMA table_info(audits)")}
    for col in ("records_flagged", "records_audited", "user_id"):
        if col not in existing:
            conn.execute(f"ALTER TABLE audits ADD COLUMN {col} INTEGER")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_audits_user ON audits(user_id)")
    conn.commit()
    return conn


def make_fingerprint(*parts):
    """Same files + same settings -> same fingerprint (used to avoid saving twice)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p if isinstance(p, bytes) else str(p).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()


def next_reference(conn):
    """Audit reference number like AUD-20261216-0001 (counter restarts each day)."""
    today = datetime.now().strftime("%Y%m%d")
    rows = conn.execute(
        "SELECT reference FROM audits WHERE reference LIKE ?", (f"AUD-{today}-%",)
    ).fetchall()
    last = max((int(r["reference"][-4:]) for r in rows), default=0)
    return f"AUD-{today}-{last + 1:04d}"


def _num(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return None if v != v else v          # NaN -> None


def _rows(audit_id, category, df):
    for r in df.to_dict("records"):
        yield (
            audit_id, category,
            str(r.get("employee_id", "")), str(r.get("pay_period", "")),
            _num(r.get("expected_salary")), _num(r.get("paid_amount")),
            _num(r.get("ml_score")), str(r.get("reason", "")),
        )


def save_audit(conn, meta, findings):
    """Save one audit. Returns (reference, is_new). Never saves the same audit twice."""
    existing = conn.execute(
        "SELECT reference FROM audits WHERE fingerprint = ?", (meta["fingerprint"],)
    ).fetchone()
    if existing:
        return existing["reference"], False

    reference = next_reference(conn)
    created = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cols = ", ".join(["reference", "created_at"] + AUDIT_COLUMNS)
    marks = ", ".join("?" * (len(AUDIT_COLUMNS) + 2))
    values = [reference, created] + [meta.get(c) for c in AUDIT_COLUMNS]

    with conn:                                   # one transaction: all or nothing
        cur = conn.execute(f"INSERT INTO audits ({cols}) VALUES ({marks})", values)
        audit_id = cur.lastrowid
        for category, df in findings.items():
            conn.executemany(
                "INSERT INTO findings (audit_id, category, employee_id, pay_period, "
                "expected_salary, paid_amount, ml_score, reason) VALUES (?,?,?,?,?,?,?,?)",
                list(_rows(audit_id, category, df)),
            )
    return reference, True


def list_audits(conn, user_id=None):
    """All audits, or only those owned by user_id."""
    if user_id is None:
        return pd.read_sql_query("SELECT * FROM audits ORDER BY id DESC", conn)
    return pd.read_sql_query("SELECT * FROM audits WHERE user_id = ? ORDER BY id DESC",
                             conn, params=(user_id,))


def get_audit(conn, reference, user_id=None):
    """One audit by reference. With user_id, only if that user owns it."""
    if user_id is None:
        row = conn.execute("SELECT * FROM audits WHERE reference = ?", (reference,)).fetchone()
    else:
        row = conn.execute("SELECT * FROM audits WHERE reference = ? AND user_id = ?",
                           (reference, user_id)).fetchone()
    return dict(row) if row else None


def get_findings(conn, audit_id):
    return pd.read_sql_query(
        "SELECT category, employee_id, pay_period, expected_salary, paid_amount, "
        "ml_score, reason FROM findings WHERE audit_id = ? ORDER BY id",
        conn, params=(audit_id,),
    )


def delete_audit(conn, reference, user_id=None):
    with conn:
        if user_id is None:
            conn.execute("DELETE FROM audits WHERE reference = ?", (reference,))
        else:
            conn.execute("DELETE FROM audits WHERE reference = ? AND user_id = ?", (reference, user_id))


def find_by_fingerprint(conn, fingerprint):
    """Reference of an already saved identical audit, or None."""
    row = conn.execute("SELECT reference FROM audits WHERE fingerprint = ?", (fingerprint,)).fetchone()
    return row["reference"] if row else None


def load_report_inputs(conn, reference, user_id=None):
    """Everything the PDF report needs: (audit dict, {category: DataFrame})."""
    audit = get_audit(conn, reference, user_id)
    if audit is None:
        raise ValueError("Audit not found for this account.")
    findings = get_findings(conn, audit["id"])
    return audit, {c: g.drop(columns="category").reset_index(drop=True) for c, g in findings.groupby("category")}


# =====================================
# ACCOUNTS (passwords stored as salted PBKDF2 hashes, never as plain text)
# =====================================

PBKDF2_ITERATIONS = 200_000
MAX_FAILED_ATTEMPTS = 5
LOCK_MINUTES = 5
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")


def hash_password(password, salt=None, iterations=PBKDF2_ITERATIONS):
    salt = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return digest.hex(), salt.hex(), iterations


def count_users(conn):
    return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def create_user(conn, username, password):
    """Returns (user dict, message). user is None when the account was not created.
    The very first account adopts audits saved before accounts existed."""
    username = (username or "").strip()
    password = password or ""
    if not USERNAME_RE.match(username):
        return None, "Username must be 3 to 30 characters: letters, numbers, dot, dash or underscore."
    if len(password) < 8:
        return None, "Password must be at least 8 characters."
    if password.lower() == username.lower():
        return None, "Password must not be the same as the username."

    first_account = count_users(conn) == 0
    pw_hash, salt, iterations = hash_password(password)
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash, salt, iterations, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (username.lower(), pw_hash, salt, iterations, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            user_id = cur.lastrowid
            if first_account:
                conn.execute("UPDATE audits SET user_id = ? WHERE user_id IS NULL", (user_id,))
    except sqlite3.IntegrityError:
        return None, "That username is already taken."
    return {"id": user_id, "username": username.lower()}, "Account created."


def verify_user(conn, username, password):
    """Returns (user dict, message). Locks the account for a few minutes after repeated failures."""
    username = (username or "").strip().lower()
    password = password or ""
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    if row is None:
        hash_password(password)                      # same work as a real check
        return None, "Invalid username or password."

    now = datetime.now()
    if row["locked_until"]:
        locked_until = datetime.fromisoformat(row["locked_until"])
        if locked_until > now:
            minutes = int((locked_until - now).total_seconds() // 60) + 1
            return None, f"Too many failed attempts. Try again in about {minutes} minute(s)."

    attempt, _, _ = hash_password(password, bytes.fromhex(row["salt"]), row["iterations"])
    if hmac.compare_digest(attempt, row["password_hash"]):
        with conn:
            conn.execute("UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?", (row["id"],))
        return {"id": row["id"], "username": row["username"]}, "Logged in."

    failed = row["failed_attempts"] + 1
    locked_until = None
    if failed >= MAX_FAILED_ATTEMPTS:
        locked_until = (now + timedelta(minutes=LOCK_MINUTES)).isoformat()
        failed = 0
    with conn:
        conn.execute("UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                     (failed, locked_until, row["id"]))
    return None, "Invalid username or password."
