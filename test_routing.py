"""End-to-end checks on action-sensitive routing. No external model."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from action_policy import VERSION
from desk import create_app, compare_routes, workflow
from routing_eval import report, gate, summarize


class RoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = report()

    def test_paired_contract(self):
        gate(self.data)
        self.assertEqual(len({p["source"] for p in self.data["pairs"]}), 6)
        self.assertEqual(len({p[k]["question"] for p in self.data["pairs"]
                              for k in ("allow", "review")}), 2*self.data["size"])
        for p in self.data["pairs"]:
            self.assertEqual(p["review"]["after"]["status"], "review")
            self.assertIsNone(p["review"]["after"]["source"])
            if p["allow"]["after"]["status"] == "draft":
                self.assertEqual(p["allow"]["after"]["source"], p["source"])

    def test_reject_all_fails_gate(self):
        fixture = copy.deepcopy(self.data)
        for pair in fixture["pairs"]:
            pair["allow"]["after"].update(status="review", source=None)
        fixture["summary"]["after"] = summarize(fixture["pairs"], "after")
        with self.assertRaises(ValueError):
            gate(fixture)

    def test_misdirected_draft_fails_gate(self):
        for key in ("review", "allow"):
            fixture = copy.deepcopy(self.data)
            fixture["pairs"][0][key]["after"].update(status="draft", source="OPS-02")
            fixture["summary"]["after"] = summarize(fixture["pairs"], "after")
            with self.assertRaises(ValueError):
                gate(fixture)

    def test_delete_requires_explicit_action(self):
        model = Mock()
        chain = workflow(model)
        for q in ["编辑草稿", "不要删除草稿", "怎么把草稿改好再删除？",
                  "我想查看草稿，别删除", "如何删除已提交的草稿", "delete the draft and email me",
                  "keep my draft", "do NOT delete this draft", "Save my draft instead of deleting it"]:
            with self.subTest(q=q):
                result = chain.invoke({"question": q})
                self.assertEqual(result["status"], "review")
                self.assertIsNone(result["source"])
        model.chat.assert_not_called()

    def test_high_similarity_does_not_override_state(self):
        case = compare_routes("怎么删除已提交的草稿")
        self.assertGreater(case["score"], 0.5)
        self.assertEqual(case["before"]["source"], "OPS-06")
        self.assertEqual(case["after"]["reason"], "wrong_state")

    def test_preview_is_read_only_and_never_calls_model(self):
        client = Mock()
        with TemporaryDirectory() as folder, TestClient(create_app(Path(folder)/"local.db", client)) as api:
            self.assertIn("/v1/preview", api.get("/compare").text)
            for q in ["修改手机号", "查看草稿", "Delete unsent draft", "Remove my phone number"]:
                reply = api.post("/v1/preview", json={"question": q})
                self.assertEqual(reply.json(), compare_routes(q))
                self.assertNotIn("question", reply.json())
            marker = "example-opaque-3721"
            self.assertNotIn(marker, api.post("/v1/preview", json={"question": marker}).text)
            self.assertEqual(api.get("/v1/review").json(), [])
            self.assertEqual(api.post("/v1/preview", json={"question": "  "}).status_code, 422)
            self.assertEqual(api.post("/v1/preview", json={"question": "x"*351}).status_code, 422)
            self.assertEqual(api.post("/v1/preview", json={"question": "draft", "request_id": "demo"}).status_code, 422)
            client.chat.assert_not_called()

    def test_decision_record_survives_restart(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"state.db"
            body = {"request_id": "case-guard", "question": "编辑草稿"}
            with TestClient(create_app(path)) as api:
                record = api.post("/v1/tickets", json=body).json()
                self.assertEqual(record["reason"], "delete_not_explicit")
                self.assertEqual(record["evidence"]["policy"], VERSION)
            with TestClient(create_app(path)) as api:
                self.assertEqual(api.get("/v1/review").json(), [record])
                self.assertEqual(api.post("/v1/tickets", json=body).json(), record)


if __name__ == "__main__":
    unittest.main()
