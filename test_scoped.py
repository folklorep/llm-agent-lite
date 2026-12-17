from unittest import TestCase
from unittest.mock import Mock
import httpx
from fastapi.testclient import TestClient
from scoped import create_app


class Scoped(TestCase):
    def setUp(self):
        self.reader = Mock(return_value=httpx.Response(200, json={}))
        self.client = TestClient(create_app(self.reader))

    def preview(self, headers):
        result = self.client.post("/v1/grounded/preview", json={"question":"Export an electronic receipt"}, headers=headers)
        self.assertEqual(result.headers["cache-control"], "private, no-store")
        self.assertEqual(result.json()["reason"],"evidence_unavailable")
        self.assertIsNone(result.json()["draft"])

    def test_unauthenticated(self):
        self.preview({})
        self.preview([("authorization","Bearer a"),("authorization","Bearer b")])
        self.reader.assert_not_called()

    def test_wrong_service(self):
        self.preview({"Authorization":"Bearer a"})
        self.reader.assert_called_once_with("OPS-05.en", "Bearer a")
        self.assertEqual(self.client.get("/tickets").status_code,404)
