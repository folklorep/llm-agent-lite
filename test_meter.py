import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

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


class MeterBoundaries(unittest.TestCase):
    def test_no_observations(self):
        summary = Meter().summary()
        self.assertEqual(summary["calls"], 0)
        self.assertIsNone(summary["p95_ms"])
        self.assertIsNone(summary["estimated_cost"])

    def test_flat_price_without_cache_breakdown(self):
        m = Meter((2, 5, None))
        with m.call() as row:
            row["usage"] = dict(prompt_tokens=200, completion_tokens=40)
        self.assertEqual(m.summary()["estimated_cost"], "0.0006")

    def test_unknown_cache_split_is_not_zero(self):
        m = Meter((2, 5, 0))
        with m.call() as row:
            row["usage"] = dict(prompt_tokens=200, completion_tokens=40)
        self.assertIsNone(m.summary()["estimated_cost"])

    def test_bad_cache_counter_invalidates_total(self):
        for bad in (-1, 3, True, "0"):
            with self.subTest(cache=bad):
                m = Meter((2, 5, 1))
                with m.call() as row:
                    row["usage"] = dict(prompt_tokens=2, completion_tokens=0, prompt_cache_hit_tokens=bad)
                self.assertEqual(m.summary()["missing_usage"], 1)
                self.assertIsNone(m.summary()["estimated_cost"])

    def test_raising_call_cannot_hide_previous_usage(self):
        m = Meter((2, 5, None))
        with m.call() as row:
            row["usage"] = dict(prompt_tokens=2, completion_tokens=3)
        with self.assertRaises(TimeoutError), m.call():
            raise TimeoutError()
        result = m.summary()
        self.assertEqual((result["calls"], result["failed"], result["known_prompt_tokens"]), (2, 1, 2))
        self.assertIsNone(result["estimated_cost"])

    @patch("llm_client.requests.post")
    def test_non_content_stream_packets(self, post):
        post.return_value.__enter__.return_value.iter_lines.return_value = [
            b"", b": ping", b"data: null", b"data: []", b'data: {"choices":[{"delta":{}}]}', b'data: {"choices":[{"delta":null}]}',
            b'data: {"choices":[{"delta":{"content":"ok"}}]}', b"data: [DONE]",
            b'data: {"choices":[{"delta":{"content":"late"}}]}']
        with patch.object(config, "validate"):
            client = LLMClient(meter=Meter())
        self.assertEqual(list(client.chat_stream([])), ["ok"])
        self.assertEqual(client.meter.summary()["missing_usage"], 1)

    @patch("llm_client.requests.post")
    def test_provider_stream_error_is_not_an_empty_success(self, post):
        response = post.return_value.__enter__.return_value
        response.iter_lines.return_value = [b'data: {"error":{"message":"private"}}']
        with patch.object(config, "validate"):
            client = LLMClient(meter=Meter())
        with self.assertRaises(RuntimeError) as error:
            list(client.chat_stream([]))
        self.assertNotIn("private", str(error.exception))
        self.assertEqual(client.meter.summary()["failed"], 1)

    @patch("llm_client.requests.post")
    def test_broken_stream_propagates_failure(self, post):
        def stream():
            yield b'data: {"choices":[{"delta":{"content":"partial"}}]}'
            raise TimeoutError("broken stream")
        post.return_value.__enter__.return_value.iter_lines.return_value = stream()
        with patch.object(config, "validate"):
            client = LLMClient(meter=Meter())
        it = client.chat_stream([])
        self.assertEqual(next(it), "partial")
        with self.assertRaises(TimeoutError):
            next(it)
        self.assertEqual(client.meter.summary()["failed"], 1)

    @patch("llm_client.requests.post")
    def test_tool_request_preserves_choice_and_payload(self, post):
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
        with patch.object(config, "validate"):
            client = LLMClient(meter=Meter())
        self.assertEqual(client.chat([], tools=tools)["content"], "ok")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["tools"], tools)
        self.assertEqual(payload["tool_choice"], "auto")
        self.assertEqual(client.meter.summary()["missing_usage"], 1)
