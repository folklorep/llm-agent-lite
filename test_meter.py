import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch, MagicMock

from cost_eval import compare
from llm_client import LLMClient, config
from meter import Meter, percentile


class Metrics(unittest.TestCase):
    def setUp(self):
        self.m = Meter((2, 10, 0.5))
        with patch.object(config, "validate"):
            self.client = LLMClient(meter=self.m)

    @patch("llm_client.requests.post")
    def test_usage(self, post):
        post.return_value.status_code = 200
        post.return_value.json.return_value = dict(choices=[dict(message={"content":"ok"})],
            usage=dict(prompt_tokens=100, completion_tokens=10, prompt_cache_hit_tokens=20))
        self.assertEqual(self.client.chat([])["content"], "ok")
        self.assertEqual(self.m.summary()["estimated_cost"], "0.00027")

    @patch("llm_client.requests.post")
    def test_partial(self, post):
        post.return_value.status_code = 401
        with self.assertRaises(RuntimeError):
            self.client.chat([{"content": "private"}])
        report = self.m.summary()
        self.assertEqual(report["failed"], 1)
        self.assertIsNone(report["estimated_cost"])
        self.assertNotIn("private", repr(vars(self.m)))

    @patch("llm_client.requests.post")
    def test_stream_final_usage(self, post):
        packet = {"usage":{"prompt_tokens":4,"completion_tokens":5,
                           "prompt_tokens_details":{"cached_tokens":4}}, "choices":[]}
        post.return_value.__enter__.return_value.iter_lines.return_value = [
            b'data: {"choices":[{"delta":{"content":"hello"}}]}',json.dumps(packet).encode(),b'data: [DONE]']
        self.assertEqual(list(self.client.chat_stream([])), ["hello"])
        self.assertEqual(self.m.summary()["estimated_cost"], "0.000052")

    def test_incomplete(self):
        for n in (1, False, -1, 1.5):
            with self.m.call() as r:
                r["usage"] = dict(prompt_tokens=n,completion_tokens=1)
        self.assertEqual(self.m.summary()["missing_usage"], 3)
        self.assertIsNone(self.m.summary()["estimated_cost"])
        for val in ("NaN", "-1", "Infinity"):
            with self.assertRaises(ValueError):
                Meter((val,0,None))

    def test_parallel(self):
        def one(_):
            with self.m.call() as r:
                r["usage"] = dict(prompt_tokens=9,completion_tokens=1,prompt_cache_hit_tokens=0)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(one, range(100)))
        self.assertEqual(self.m.summary()["calls"], 100)
        self.assertEqual(percentile(range(1, 101), .95), 95)

    def test_pairs(self):
        a,b = compare()
        self.assertEqual((a["requests"], b["requests"]), (56,56))
        self.assertEqual((a["model"]["calls"], b["model"]["calls"]), (49,26))
        self.assertEqual(b["model"]["missing_usage"], 26)
