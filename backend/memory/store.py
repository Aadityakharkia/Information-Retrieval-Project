"""
backend/memory/store.py
Private per-patient storage (SQLite): prescription text, health profile and search history.

The browser holds a random token in an HttpOnly cookie; only its SHA-256 is stored here, so the
database alone cannot be used to impersonate a patient. Every query is scoped by patient id.
The uploaded PDF itself is never written to disk - only its extracted text.
"""

import hashlib
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (id TEXT PRIMARY KEY, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY AUTOINCREMENT, patient TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
  filename TEXT NOT NULL, pages INTEGER NOT NULL, text TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY AUTOINCREMENT, patient TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
  query TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, UNIQUE(patient, query));
CREATE TABLE IF NOT EXISTS profiles (
  patient TEXT PRIMARY KEY REFERENCES patients(id) ON DELETE CASCADE,
  name TEXT, gender TEXT, age INTEGER, height_cm REAL, weight_kg REAL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS idx_doc_patient ON documents(patient);
CREATE INDEX IF NOT EXISTS idx_hist_patient ON history(patient, created);
CREATE TABLE IF NOT EXISTS verifications (
  id INTEGER PRIMARY KEY AUTOINCREMENT, patient TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
  report TEXT NOT NULL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS idx_verify_patient ON verifications(patient, created);
CREATE TABLE IF NOT EXISTS verification_totals (
  patient TEXT PRIMARY KEY REFERENCES patients(id) ON DELETE CASCADE,
  supported INTEGER NOT NULL DEFAULT 0, contradicted INTEGER NOT NULL DEFAULT 0,
  mixed INTEGER NOT NULL DEFAULT 0, inconclusive INTEGER NOT NULL DEFAULT 0);
"""


def patient_id(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class PatientStore:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path or config.PRIVATE_DB_PATH)
        self._ready = False

    @contextmanager
    def _db(self):
        if not self._ready:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(self.path.parent, 0o700)
        con = sqlite3.connect(self.path, timeout=10)
        try:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA foreign_keys = ON")
            con.execute("PRAGMA secure_delete = ON")  # overwrite deleted medical text on disk
            if not self._ready:
                con.executescript(_SCHEMA)
                os.chmod(self.path, 0o600)
                self._ready = True
            with con:
                yield con
        finally:
            con.close()

    @staticmethod
    def _ensure(con, pid: str) -> None:
        con.execute("INSERT OR IGNORE INTO patients(id, created) VALUES (?, ?)", (pid, time.time()))

    # --- prescriptions ---------------------------------------------------
    def add_document(self, pid: str, filename: str, pages: int, text: str) -> int:
        with self._db() as con:
            self._ensure(con, pid)
            return con.execute("INSERT INTO documents(patient, filename, pages, text, created) VALUES (?,?,?,?,?)",
                               (pid, filename, pages, text, time.time())).lastrowid

    def documents(self, pid: str) -> List[Dict[str, Any]]:
        with self._db() as con:
            return [dict(r) for r in con.execute(
                "SELECT id, filename, pages, text, created FROM documents WHERE patient=? ORDER BY created DESC", (pid,))]

    def delete_document(self, pid: str, doc_id: int) -> bool:
        with self._db() as con:
            return con.execute("DELETE FROM documents WHERE patient=? AND id=?", (pid, doc_id)).rowcount > 0

    # --- health profile ---------------------------------------------------
    PROFILE_FIELDS = ("name", "gender", "age", "height_cm", "weight_kg")

    def profile(self, pid: Optional[str]) -> Optional[Dict[str, Any]]:
        if not pid:
            return None
        with self._db() as con:
            row = con.execute("SELECT name, gender, age, height_cm, weight_kg, updated FROM profiles WHERE patient=?", (pid,)).fetchone()
            return dict(row) if row else None

    def save_profile(self, pid: str, values: Dict[str, Any]) -> None:
        with self._db() as con:
            self._ensure(con, pid)
            cols = self.PROFILE_FIELDS
            con.execute(f"INSERT INTO profiles(patient, {', '.join(cols)}, updated) VALUES (?, {', '.join('?' * len(cols))}, ?) "
                        f"ON CONFLICT(patient) DO UPDATE SET {', '.join(f'{c}=excluded.{c}' for c in cols)}, updated=excluded.updated",
                        (pid, *[values.get(c) for c in cols], time.time()))

    def delete_profile(self, pid: str) -> bool:
        with self._db() as con:
            return con.execute("DELETE FROM profiles WHERE patient=?", (pid,)).rowcount > 0

    # --- search history --------------------------------------------------
    def add_search(self, pid: str, query: str, status: str) -> None:
        with self._db() as con:
            self._ensure(con, pid)
            con.execute("INSERT INTO history(patient, query, status, created) VALUES (?,?,?,?) "
                        "ON CONFLICT(patient, query) DO UPDATE SET status=excluded.status, created=excluded.created",
                        (pid, query, status, time.time()))
            con.execute("DELETE FROM history WHERE patient=? AND id NOT IN "
                        "(SELECT id FROM history WHERE patient=? ORDER BY created DESC, id DESC LIMIT ?)",
                        (pid, pid, config.HISTORY_LIMIT))

    def history(self, pid: str, limit: int = config.HISTORY_LIMIT) -> List[Dict[str, Any]]:
        with self._db() as con:
            return [dict(r) for r in con.execute(
                "SELECT id, query, status, created FROM history WHERE patient=? ORDER BY created DESC, id DESC LIMIT ?", (pid, limit))]

    def delete_search(self, pid: str, item_id: int) -> bool:
        with self._db() as con:
            return con.execute("DELETE FROM history WHERE patient=? AND id=?", (pid, item_id)).rowcount > 0

    def clear_history(self, pid: str) -> int:
        with self._db() as con:
            return con.execute("DELETE FROM history WHERE patient=?", (pid,)).rowcount

    def delete_patient(self, pid: str) -> None:
        with self._db() as con:
            con.execute("DELETE FROM patients WHERE id=?", (pid,))

    def add_verification(self, pid: str, report: Dict[str, Any]) -> Dict[str, Any]:
        created = time.time()
        with self._db() as con:
            self._ensure(con, pid)
            self._verification_totals(con, pid)
            counts = {k: 0 for k in ("supported", "contradicted", "mixed", "inconclusive")}
            for check in report.get("checks", []):
                verdict = check.get("verdict", "inconclusive")
                counts[verdict if verdict in counts else "inconclusive"] += 1
            con.execute("UPDATE verification_totals SET supported=supported+?, contradicted=contradicted+?, "
                        "mixed=mixed+?, inconclusive=inconclusive+? WHERE patient=?",
                        (*counts.values(), pid))
            item_id = con.execute("INSERT INTO verifications(patient, report, created) VALUES (?,?,?)",
                                  (pid, json.dumps(report, ensure_ascii=False), created)).lastrowid
            con.execute("DELETE FROM verifications WHERE patient=? AND id NOT IN "
                        "(SELECT id FROM verifications WHERE patient=? ORDER BY created DESC, id DESC LIMIT ?)",
                        (pid, pid, config.VERIFICATION_HISTORY_LIMIT))
        return {**report, "id": item_id, "created": created}

    @staticmethod
    def _verification_totals(con, pid):
        row = con.execute("SELECT supported, contradicted, mixed, inconclusive FROM verification_totals WHERE patient=?", (pid,)).fetchone()
        if row:
            return dict(row)
        counts = {k: 0 for k in ("supported", "contradicted", "mixed", "inconclusive")}
        for old in con.execute("SELECT report FROM verifications WHERE patient=?", (pid,)):
            for check in json.loads(old["report"]).get("checks", []):
                verdict = check.get("verdict", "inconclusive")
                counts[verdict if verdict in counts else "inconclusive"] += 1
        con.execute("INSERT INTO verification_totals(patient, supported, contradicted, mixed, inconclusive) VALUES (?,?,?,?,?)", (pid, *counts.values()))
        return counts

    def verification_stats(self, pid=None, *, sitewide=False):
        counts = {k: 0 for k in ("supported", "contradicted", "mixed", "inconclusive")}
        if sitewide:
            with self._db() as con:
                # Backfill databases created before aggregate counters were introduced.
                for row in con.execute("SELECT DISTINCT patient FROM verifications WHERE patient NOT IN (SELECT patient FROM verification_totals)").fetchall():
                    self._verification_totals(con, row["patient"])
                row = con.execute("SELECT COALESCE(SUM(supported),0) AS supported, COALESCE(SUM(contradicted),0) AS contradicted, "
                                  "COALESCE(SUM(mixed),0) AS mixed, COALESCE(SUM(inconclusive),0) AS inconclusive FROM verification_totals").fetchone()
                counts = dict(row)
        elif pid:
            with self._db() as con:
                if con.execute("SELECT 1 FROM patients WHERE id=?", (pid,)).fetchone():
                    counts = self._verification_totals(con, pid)
        return {**counts, "total": sum(counts.values())}

    def verifications(self, pid: str) -> List[Dict[str, Any]]:
        with self._db() as con:
            return [{**json.loads(r["report"]), "id": r["id"], "created": r["created"]} for r in con.execute(
                "SELECT id, report, created FROM verifications WHERE patient=? ORDER BY created DESC, id DESC LIMIT ?",
                (pid, config.VERIFICATION_HISTORY_LIMIT))]

    def delete_verification(self, pid: str, item_id: int) -> bool:
        with self._db() as con:
            return con.execute("DELETE FROM verifications WHERE patient=? AND id=?", (pid, item_id)).rowcount > 0
