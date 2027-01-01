"""SQLite store for bookings, chat sessions and handoff tickets."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    patient_name TEXT NOT NULL,
    doctor_id TEXT NOT NULL,
    date TEXT NOT NULL,
    time TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TEXT NOT NULL,
    cancelled_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_booking_per_slot
    ON bookings (doctor_id, date, time) WHERE status = 'active';

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    messages TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS handoffs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._schema_lock = threading.Lock()
        self._schema_ready = False

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=10.0)
        con.row_factory = sqlite3.Row
        if not self._schema_ready:
            with self._schema_lock:
                if not self._schema_ready:
                    con.executescript(SCHEMA)
                    try:
                        con.execute("PRAGMA journal_mode=WAL")
                    except sqlite3.OperationalError:
                        pass
                    self._schema_ready = True
        return con

    # --- bookings ---------------------------------------------------------

    def book(
        self,
        *,
        session_id: str,
        patient_name: str,
        doctor_id: str,
        date: str,
        time: str,
    ) -> tuple[dict | None, str | None]:
        """Insert an active booking. Returns (booking, error). The unique index
        on active slots stops a double booking, also across processes."""
        now = _now()
        with self._write_lock:
            con = self._connect()
            try:
                cur = con.execute(
                    "INSERT INTO bookings (session_id, patient_name, doctor_id, date, time, status, created_at)"
                    " VALUES (?, ?, ?, ?, ?, 'active', ?)",
                    (session_id, patient_name, doctor_id, date, time, now),
                )
                con.commit()
                booking_id = cur.lastrowid
            except sqlite3.IntegrityError:
                return None, "slot_taken"
            finally:
                con.close()
        return {
            "id": booking_id,
            "session_id": session_id,
            "patient_name": patient_name,
            "doctor_id": doctor_id,
            "date": date,
            "time": time,
            "status": "active",
            "created_at": now,
        }, None

    def cancel(
        self,
        *,
        booking_id: int | None = None,
        doctor_id: str | None = None,
        date: str | None = None,
        time: str | None = None,
        patient_name: str | None = None,
    ) -> dict | None:
        """Cancel an active booking by id, or by slot plus patient name."""
        now = _now()
        with self._write_lock:
            con = self._connect()
            try:
                if booking_id is not None:
                    row = con.execute(
                        "SELECT * FROM bookings WHERE id = ? AND status = 'active'", (booking_id,)
                    ).fetchone()
                else:
                    row = con.execute(
                        "SELECT * FROM bookings WHERE status = 'active' AND doctor_id = ?"
                        " AND date = ? AND time = ? AND lower(patient_name) = lower(?)",
                        (doctor_id, date, time, patient_name),
                    ).fetchone()
                if row is None:
                    return None
                con.execute(
                    "UPDATE bookings SET status = 'cancelled', cancelled_at = ? WHERE id = ?",
                    (now, row["id"]),
                )
                con.commit()
                booking = dict(row)
                booking["status"] = "cancelled"
                booking["cancelled_at"] = now
                return booking
            finally:
                con.close()

    def active_slots(
        self, doctor_id: str | None = None, date: str | None = None
    ) -> set[tuple[str, str, str]]:
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT doctor_id, date, time FROM bookings WHERE status = 'active'"
            ).fetchall()
        finally:
            con.close()
        return {
            (row["doctor_id"], row["date"], row["time"])
            for row in rows
            if (doctor_id is None or row["doctor_id"] == doctor_id)
            and (date is None or row["date"] == date)
        }

    def active_bookings(self, session_id: str | None = None) -> list[dict]:
        con = self._connect()
        try:
            sql = (
                "SELECT id, session_id, patient_name, doctor_id, date, time, status, created_at"
                " FROM bookings WHERE status = 'active'"
            )
            params: tuple = ()
            if session_id is not None:
                sql += " AND session_id = ?"
                params = (session_id,)
            rows = con.execute(sql + " ORDER BY id", params).fetchall()
        finally:
            con.close()
        return [dict(row) for row in rows]

    def has_active_booking(self, session_id: str) -> bool:
        return bool(self.active_bookings(session_id))

    # --- chat sessions ----------------------------------------------------

    def load_messages(self, session_id: str, limit: int = 40) -> list[dict]:
        con = self._connect()
        try:
            row = con.execute(
                "SELECT messages FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        finally:
            con.close()
        if row is None:
            return []
        messages = json.loads(row["messages"])
        if len(messages) <= limit:
            return messages
        trimmed = messages[-limit:]
        # Start at a user message so tool calls keep their matching tool results.
        while trimmed and trimmed[0].get("role") != "user":
            trimmed.pop(0)
        return trimmed

    def save_messages(self, session_id: str, new_messages: list[dict]) -> None:
        if not new_messages:
            return
        now = _now()
        with self._write_lock:
            con = self._connect()
            try:
                row = con.execute(
                    "SELECT messages FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                existing = json.loads(row["messages"]) if row else []
                existing.extend(new_messages)
                con.execute(
                    "INSERT INTO sessions (session_id, messages, updated_at) VALUES (?, ?, ?)"
                    " ON CONFLICT(session_id) DO UPDATE SET"
                    " messages = excluded.messages, updated_at = excluded.updated_at",
                    (session_id, json.dumps(existing), now),
                )
                con.commit()
            finally:
                con.close()

    # --- handoffs ---------------------------------------------------------

    def add_handoff(self, *, session_id: str, reason: str, summary: str) -> int:
        with self._write_lock:
            con = self._connect()
            try:
                cur = con.execute(
                    "INSERT INTO handoffs (session_id, reason, summary, created_at) VALUES (?, ?, ?, ?)",
                    (session_id, reason, summary, _now()),
                )
                con.commit()
                return int(cur.lastrowid)
            finally:
                con.close()

    def get_handoffs(self, session_id: str) -> list[dict]:
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT id, session_id, reason, summary, created_at FROM handoffs"
                " WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        finally:
            con.close()
        return [dict(row) for row in rows]
