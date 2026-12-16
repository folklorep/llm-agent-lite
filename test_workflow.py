"""Recovery, overlap, routing and API regression tests."""
import sqlite3
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from compare_desk import PROBES, Stub
from desk import create_app, workflow
from ticket_store import TicketStore


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.db"
        self.store = TicketStore(self.path)
        self.api = TestClient(create_app(self.path))
        self.addCleanup(self.api.close)
        self.cmd = {"request_id": "demo-1", "question": "补件后多久到账？"}

    def test_controls_and_exceptions(self):
        for q, expected in PROBES:
            with self.subTest(q=q):
                r = workflow().invoke({"question": q})
                self.assertEqual((r["source"] or {}).get("id", r["status"]), expected)
                self.assertIn("margin", r["evidence"])

    def test_exception_bypasses_inference(self):
        mock = Mock()
        for q in ["不要删除我的草稿", "I can't update my phone number", "误删草稿怎么办"]:
            self.assertEqual(workflow(mock).invoke({"question": q})["reason"], "exception_request")
        mock.chat.assert_not_called()

    def test_same_id_across_apps(self):
        model = Stub()
        with TestClient(create_app(self.path, model)) as a, TestClient(create_app(self.path, model)) as b:
            barrier = threading.Barrier(12, timeout=15)
            def submit(i):
                barrier.wait()
                r = [a, b][i % 2].post("/v1/tickets", json={"request_id": "race", "question": "导出电子回单"})
                self.assertEqual(r.status_code, 200)
                return r.json()
            with ThreadPoolExecutor(max_workers=12) as executor:
                rows = list(executor.map(submit, range(12)))
        self.assertEqual(len({r["trace_id"] for r in rows}), 1)
        self.assertEqual(model.calls, 1)

    def test_different_ids_do_not_block_each_other(self):
        gate = threading.Barrier(2, timeout=5)
        def run(x):
            gate.wait()
            return {"status": "draft"}
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = list(pool.map(lambda k: self.store.submit(k, "q", run), ["req1", "req2"]))
        self.assertEqual(len({r["trace_id"] for r in rows}), 2)

    def test_crash_takeover_and_late_writer(self):
        late = TicketStore(self.path, lease_seconds=0)
        def slow(x):
            self.assertEqual(self.store.read("demo")["status"], "retry_required")
            self.store.submit("demo", "q", lambda _: dict(status="draft", draft="new"))
            return dict(status="draft", draft="stale")
        self.assertEqual(late.submit("demo", "q", slow)["draft"], "new")
        self.assertEqual(self.store.read("demo")["draft"], "new")

    def test_no_infinite_wait_or_conflicting_work(self):
        other = TicketStore(self.path, wait_seconds=0)
        unused = Mock()
        def run(x):
            self.assertEqual(other.submit("key", "q", unused)["status"], "processing")
            with self.assertRaises(HTTPException) as conflict:
                other.submit("key", "different", unused)
            self.assertEqual(conflict.exception.status_code, 409)
            self.assertEqual(other.read("key")["status"], "processing")
            return dict(status="draft")
        self.store.submit("key", "q", run)
        unused.assert_not_called()

    def test_processing_response(self):
        with patch.object(TicketStore, "submit", return_value={"status": "processing"}):
            r = self.api.post("/v1/tickets", json=self.cmd)
            self.assertEqual((r.status_code, r.headers["retry-after"]), (202, "1"))

    def test_error_releases_reservation(self):
        with self.assertRaises(RuntimeError):
            self.store.submit("demo", "q", Mock(side_effect=RuntimeError()))
        result = self.store.submit("demo", "q", lambda _: dict(status="draft"))
        self.assertEqual(result["status"], "draft")

    def test_replay_after_resolution(self):
        original = self.api.post("/v1/tickets", json=self.cmd).json()
        decision = {"note": "已核对，需等待业务确认"}
        url = "/v1/review/demo-1/resolve"
        self.assertEqual(self.api.post(url, json={"note": " "}).status_code, 422)
        resolved = self.api.post(url, json=decision).json()
        self.assertEqual(resolved["resolution"], decision["note"])
        self.assertEqual(resolved["status"], "closed")
        self.assertEqual(resolved["trace_id"], original["trace_id"])
        self.assertIsNone(resolved["draft"])
        with TestClient(create_app(self.path)) as api:
            self.assertEqual(api.get("/v1/tickets/demo-1").json(), resolved)
            self.assertEqual(api.get("/v1/review?state=closed").json(), [resolved])
            self.assertEqual(api.post("/v1/tickets", json=self.cmd).json(), resolved)
            self.assertEqual(api.get("/v1/review").json(), [])

    def test_legacy_closed_row(self):
        self.api.post("/v1/tickets", json=self.cmd)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE tickets SET status='closed'")
        db.close()
        self.assertEqual(self.api.post("/v1/tickets", json=self.cmd).json()["status"], "closed")

    def test_only_one_reviewer_can_close(self):
        self.api.post("/v1/tickets", json=self.cmd)
        with ThreadPoolExecutor(max_workers=2) as pool:
            codes = list(pool.map(lambda n: self.api.post("/v1/review/demo-1/resolve",
                                                         json={"note": str(n)}).status_code, range(2)))
        self.assertEqual(sorted(codes), [200, 404])
