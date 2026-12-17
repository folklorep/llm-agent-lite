"""Local SQLite workflow state. Model inference never holds a write transaction."""
import hashlib
import json
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from fastapi import HTTPException


def payload(row):
    # Old databases kept a stale 'review' in JSON after the status column changed.
    value = json.loads(row["payload"])
    value["status"] = row["status"]
    if row["status"] == "closed":
        value["draft"] = None
    return value


class TicketStore:
    def __init__(self, path, lease_seconds=120, wait_seconds=2):
        # Serialize only short local writes; inference and retry sleeps stay outside.
        # Other app instances still coordinate via SQLite transactions.
        self._writer = threading.Lock()
        self.path = path
        self.lease_seconds = lease_seconds
        self.wait_seconds = wait_seconds
        with closing(self.connect()) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS tickets(
              request_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
              status TEXT NOT NULL, payload TEXT NOT NULL, created REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS by_queue ON tickets(status,created);
            CREATE TABLE IF NOT EXISTS inflight(
              request_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
              owner TEXT NOT NULL, expires REAL NOT NULL);
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def check(row, fingerprint):
        if row and row["fingerprint"] != fingerprint:
            raise HTTPException(409, "该请求号已用于其他问题。")

    def reserve(self, key, fingerprint, owner):
        with self._writer, closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            saved = db.execute("SELECT * FROM tickets WHERE request_id=?", (key,)).fetchone()
            if saved:
                self.check(saved, fingerprint)
                return payload(saved)
            active = db.execute("SELECT * FROM inflight WHERE request_id=?", (key,)).fetchone()
            self.check(active, fingerprint)
            now = time.time()
            if active and active["expires"] > now:
                return {"request_id": key, "status": "processing"}
            db.execute("INSERT OR REPLACE INTO inflight VALUES(?,?,?,?)",
                       (key, fingerprint, owner, now + self.lease_seconds))
            return None

    def submit(self, key, question, invoke):
        digest = hashlib.sha256(question.encode()).hexdigest()
        owner = uuid.uuid4().hex
        end = time.monotonic() + self.wait_seconds
        delay = 0.035
        while True:
            prior = self.reserve(key, digest, owner)
            if prior is None:
                break
            if prior["status"] != "processing" or time.monotonic() >= end:
                return prior
            time.sleep(delay)
            delay = min(delay * 1.6, 0.20)
        try:
            start = time.perf_counter()
            result = invoke({"question": question})
            if result["status"] == "review":
                result["question"] = question
            result.update(request_id=key, trace_id=owner,
                          workflow_ms=round((time.perf_counter() - start)*1000, 3))
            with self._writer, closing(self.connect()) as db, db:
                # A replaced worker must never overwrite a more recent result.
                row = db.execute("DELETE FROM inflight WHERE request_id=? AND owner=?", (key, owner))
                if row.rowcount == 1:
                    db.execute("INSERT INTO tickets VALUES(?,?,?,?,?)",
                               (key, digest, result["status"], json.dumps(result, ensure_ascii=False),
                                time.time()))
                    return result
                saved = db.execute("SELECT * FROM tickets WHERE request_id=?", (key,)).fetchone()
                if saved:
                    self.check(saved, digest)
                    return payload(saved)
                raise HTTPException(409, "处理权已转移，请使用原请求号重试。")
        except BaseException:
            with self._writer, closing(self.connect()) as db, db:
                db.execute("DELETE FROM inflight WHERE request_id=? AND owner=?", (key, owner))
            raise

    def read(self, key):
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM tickets WHERE request_id=?", (key,)).fetchone()
            if row:
                return payload(row)
            lease = db.execute("SELECT expires FROM inflight WHERE request_id=?", (key,)).fetchone()
            if lease:
                state = "processing" if lease[0] > time.time() else "retry_required"
                return dict(request_id=key, status=state)
            raise HTTPException(404, "未找到该工单。")

    def queue(self, state):
        order = "ASC" if state == "review" else "DESC"
        with closing(self.connect()) as db:
            return [payload(r) for r in db.execute(
                f"SELECT * FROM tickets WHERE status=? ORDER BY created {order} LIMIT 100", (state,))]

    def close(self, key, note):
        with self._writer, closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM tickets WHERE request_id=? AND status='review'",
                             (key,)).fetchone()
            if not row:
                raise HTTPException(404, "没有待复核的记录")
            result = payload(row)
            result.update(status="closed", draft=None, resolution=note, closed_at=time.time())
            db.execute("UPDATE tickets SET status='closed', payload=? WHERE request_id=?",
                       (json.dumps(result, ensure_ascii=False), key))
            return result
