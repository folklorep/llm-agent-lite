"""Source verification tests. No API credentials, outbound HTTP or customer data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from fastapi.testclient import TestClient
import httpx
from desk import create_app


class GroundingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.reader = Mock()
        self.model = Mock()
        self.api = TestClient(create_app(Path(folder.name)/"demo.db", self.model, reader=self.reader))
        self.addCleanup(self.api.close)
        self.q = {"question": "Export an electronic receipt"}
        self.data = dict(topic="OPS-05.en", revision=1, doc_id="d_demo", page=2,
                         name="guide.pdf", chunk_index=3, digest="a"*64, sha256="b"*64,
                         quote="Go to History and choose Export receipt.")
        self.reader.return_value = httpx.Response(200, json=self.data)

    def preview(self):
        return self.api.post("/v1/grounded/preview", json=self.q).json()

    def test_exact_match_and_no_write(self):
        result = self.preview()
        self.assertEqual(result["draft"], self.data["quote"])
        self.reader.assert_called_once_with("OPS-05.en")
        body = dict(self.q, source=result["source"], draft=result["draft"])
        self.assertEqual(self.api.post("/v1/grounded/check", json=body).json()["status"], "verified")
        self.assertEqual(self.api.get("/v1/review").json(), [])
        self.model.chat.assert_not_called()

    def test_silent_edits_are_rejected(self):
        for changes in ({"page": 4}, {"digest": "c"*64}, {"quote": "Invented."}, {"doc_id": "other"}):
            body = dict(self.q, source=dict(self.data, **changes), draft=self.data["quote"])
            r = self.api.post("/v1/grounded/check", json=body).json()
            self.assertEqual(r["reason"], "citation_mismatch")
            self.assertIsNone(r["draft"])

    def test_quote_must_match_exactly(self):
        body = dict(self.q, source=self.data, draft=self.data["quote"]+" ")
        r = self.api.post("/v1/grounded/check", json=body).json()
        self.assertEqual(r["reason"], "citation_mismatch")

    def test_no_cross_language_fallback(self):
        self.reader.return_value = httpx.Response(200, json=dict(self.data, topic="OPS-05.zh"))
        self.assertEqual(self.preview()["reason"], "topic_mismatch")

    def test_fail_closed(self):
        for status in [200, 302, 404, 409, 410, 500]:
            self.reader.return_value = httpx.Response(status, content=b"not JSON")
            result = self.preview()
            self.assertEqual(result["status"], "review")
            self.assertIsNone(result["source"])
        self.reader.side_effect = httpx.ReadTimeout("simulated")
        self.assertEqual(self.preview()["reason"], "evidence_unavailable")

    def test_precheck_precedes_external_lookup(self):
        self.q = {"question": "Keep my unsent draft"}
        self.assertEqual(self.preview()["status"], "review")
        self.reader.assert_not_called()

    def test_server_address_is_not_a_request_parameter(self):
        payload = dict(self.q, url="http://example.invalid")
        self.assertEqual(self.api.post("/v1/grounded/preview", json=payload).status_code, 422)
        self.reader.assert_not_called()
