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


class MetricChecks(unittest.TestCase):
    url = "/v1/grounded/verify-metric"

    def setUp(self):
        import scoped
        self.claim = dict(topic="MET-05.en", month="2026-11", metric="p95_latency",
                          value="125.00", unit="ms", revision=2)
        self.evidence = dict(topic="MET-05.en", revision=2, doc_id="d_demo", page=2,
                             name="report.pdf", chunk_index=3, digest="a"*64, sha256="b"*64,
                             quote="MET-05.en | 2026-11 | p95_latency | 125 ms")
        self.reader = Mock()
        self.headers = {"Authorization": "Bearer disposable"}
        self.api = TestClient(scoped.create_app(self.reader))
        self.addCleanup(self.api.close)

    def check(self, source, **changes):
        self.reader.return_value = httpx.Response(
            200, json=source, headers={"X-Content-Scope": "workspace"})
        response = self.api.post(self.url, json=dict(self.claim, **changes), headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response.headers["cache-control"])
        result = response.json()
        self.assertIsNone(result["draft"])
        if result["status"] == "review":
            self.assertIsNone(result["source"])
        return result

    def test_decimal_match_only_returns_selected_line(self):
        evidence = dict(self.evidence, quote=self.evidence["quote"] +
                        "; MET-05.en | 2026-12 | requests | 121 count")
        result = self.check(evidence)
        self.assertEqual(result["source"], self.evidence)
        self.assertEqual(result["status"], "verified")
        self.reader.assert_called_once_with("MET-05.en", "Bearer disposable")

    def test_never_combines_different_months_or_metrics(self):
        source = dict(self.evidence, quote=self.evidence["quote"] +
                      "; MET-05.en | 2026-12 | requests | 125 count")
        for updates in [dict(month="2026-12"), dict(metric="requests", unit="count", value="125")]:
            self.assertEqual(self.check(source, **updates)["reason"], "metric_missing")

    def test_number_unit_and_revision(self):
        for updates, why in [(dict(value="125.000001"), "value_mismatch"),
                             (dict(unit="s"), "unit_mismatch"),
                             (dict(revision=1), "stale_revision")]:
            self.assertEqual(self.check(self.evidence, **updates)["reason"], why)

    def test_duplicates_and_any_malformed_row_fail_closed(self):
        row = self.evidence["quote"]
        for extra, why in [(row, "ambiguous_metric"),
                           (row.replace("125", "126"), "ambiguous_metric"),
                           (row.replace(".en", ".zh"), "topic_mismatch"),
                           ("125 ms", "invalid_metric_source"),
                           (row.replace("125 ms", "1e2 ms"), "invalid_metric_source"),
                           (row.replace("ms", "count"), "invalid_metric_source")]:
            with self.subTest(extra=extra):
                self.assertEqual(self.check(dict(self.evidence, quote=row+";"+extra))["reason"], why)

    def test_percentages_and_counts(self):
        for metric, value, unit in [("success_rate", "99.50", "%"), ("requests", "0", "count")]:
            quote = f"MET-05.zh | 2026-11 | {metric} | {value} {unit}"
            data = dict(self.evidence, quote=quote, topic="MET-05.zh")
            self.assertEqual(self.check(data, topic="MET-05.zh", metric=metric, unit=unit,
                                        value=value)["status"], "verified")

    def test_invalid_payload_is_rejected_before_reader(self):
        for updates in [dict(month="2026-13"), dict(topic="OPS-05.en"), dict(topic="../MET-05.en"),
                        dict(unit="count"), dict(value=True), dict(value="-1"), dict(value=125),
                        dict(value="NaN"), dict(value="1.0000001"), dict(value="1e2"),
                        dict(metric="requests", unit="count", value="1.1"),
                        dict(metric="success_rate", unit="%", value="100.01"),
                        dict(quote=self.evidence["quote"]), dict(revision=False)]:
            response = self.api.post(self.url, headers=self.headers, json=dict(self.claim, **updates))
            self.assertEqual(response.status_code, 422, updates)
        self.reader.assert_not_called()

    def test_scope_required_and_wrong_source_rejected(self):
        response = self.api.post(self.url, json=self.claim)
        self.assertEqual(response.json()["reason"], "evidence_unavailable")
        self.reader.assert_not_called()
        self.reader.return_value = httpx.Response(200, json=self.evidence)
        response = self.api.post(self.url, json=self.claim, headers=self.headers)
        self.assertEqual(response.json()["reason"], "evidence_unavailable")
        wrong = dict(self.evidence, topic="MET-04.en")
        self.assertEqual(self.check(wrong)["reason"], "topic_mismatch")
        self.assertEqual(self.check(dict(wrong, topic="OPS-05.en"))["reason"], "evidence_unavailable")

    def test_disabled_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            with TestClient(create_app(Path(tmp) / "demo.db", Mock())) as api:
                self.assertEqual(api.post(self.url, json=self.claim).json()["reason"], "reader_disabled")
