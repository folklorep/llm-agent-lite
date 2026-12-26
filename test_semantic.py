"""Local tests. No network or API credentials required."""
import concurrent.futures
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bge_assets
import rag

try:
    import numpy as np
except ImportError:
    np = None


class SelectionTests(unittest.TestCase):
    def test_automatic_choice_and_explicit_error(self):
        with patch("bge_assets.ready", return_value=False):
            self.assertEqual(rag.resolve_mode("auto"), "keyword")
            with self.assertRaisesRegex(RuntimeError, "bge_assets.py"):
                rag.retrieve("测试", mode="hybrid")
        with patch("bge_assets.ready", return_value=True):
            self.assertEqual(rag.resolve_mode("auto"), "hybrid")
            self.assertEqual(rag.resolve_mode("vector"), "vector")

    def test_context_restored_on_error(self):
        original = rag.resolve_mode()
        with self.assertRaises(ValueError):
            with rag.use_mode("vector"):
                self.assertEqual(rag.resolve_mode(), "vector")
                raise ValueError()
        self.assertEqual(rag.resolve_mode(), original)

    def test_parallel_chats_are_isolated(self):
        import threading
        barrier = threading.Barrier(2, timeout=5)

        def run(mode):
            with rag.use_mode(mode):
                barrier.wait()
                return rag.resolve_mode()

        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            modes = ["keyword", "hybrid"]
            self.assertEqual(list(pool.map(run, modes)), modes)

    def test_missing_or_corrupt_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tokenizer.json").write_bytes(b"corrupt")
            with self.assertRaisesRegex(RuntimeError, "tokenizer"):
                bge_assets.verify(root)

    def test_tools_keep_source(self):
        from tools import search_knowledge
        with rag.use_mode("keyword"):
            self.assertIn("[1] 学习笔记.md", search_knowledge("两数之和"))


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"text": f"目标 {i}", "tag": "示例", "source": "fixture"} for i in range(4)]
        self.order = patch.object(rag, "_retrieve_keyword", return_value=self.rows)
        self.order.start()
        self.addCleanup(self.order.stop)
        client = patch("llm_client.LLMClient")
        self.chat = client.start().return_value.chat
        self.addCleanup(client.stop)

    def run_rank(self, content):
        self.chat.return_value = {"content": content}
        return rag._retrieve_rerank("目标", self.rows, 2)

    def test_explicit_none_is_not_a_transport_error(self):
        self.assertEqual(self.run_rank(" 无\n"), [])

    def test_invalid_reply_cannot_select_incidental_digits(self):
        for content in ("推荐 3，相关度 0.6", "-3", "3.1", "3,99", "", None):
            with self.subTest(content=content):
                self.assertEqual(self.run_rank(content), self.rows[:2])

    def test_timeout_preserves_coarse_order(self):
        self.chat.side_effect = TimeoutError()
        self.assertEqual(self.run_rank("ignored"), self.rows[:2])

    def test_respects_order_and_deduplicates(self):
        self.assertEqual(self.run_rank(" 3， 3, 1 "), [self.rows[3], self.rows[1]])

    def test_short_list_never_calls_model(self):
        self.assertEqual(rag._retrieve_rerank("目标", self.rows, 4), self.rows)
        self.chat.assert_not_called()


class FakeEncoder:
    cache_id = "fake"

    def query(self, text):
        return np.eye(1, 512, int(text == "missing") * 3, dtype=np.float32)[0]

    def passage(self, text):
        eye = np.eye(4, 512, dtype=np.float32)
        return eye[[1, 0]] if text == "long" else eye[[2]]


@unittest.skipIf(np is None, "NumPy unavailable")
class RankingTests(unittest.TestCase):
    def test_rank_fusion(self):
        from semantic import rank_fusion
        result = rank_fusion([0, 0, 2], [1, 2])
        self.assertEqual([i for i, _, _ in result], [2, 0, 1])
        self.assertAlmostEqual(result[0][1], 2 / 62)
        self.assertEqual(result[0][2], {"semantic": 2, "tfidf": 2})
        self.assertEqual(rank_fusion([], []), [])
        with self.assertRaises(ValueError):
            rank_fusion([0], [], 0)

    def test_max_window_and_parent_deduplication(self):
        from semantic import LocalIndex
        idx = LocalIndex([{"text": "short"}, {"text": "long"}], FakeEncoder())
        self.assertEqual(len(idx.matrix), 3)
        for hybrid in (True, False):
            hits = idx.search("test", 9, hybrid=hybrid)
            self.assertEqual([r["text"] for r in hits], ["long", "short"])
            self.assertFalse(idx.search("missing", hybrid=hybrid))
            self.assertFalse(idx.search(" ", hybrid=hybrid))
            self.assertFalse(idx.search("test", 0, hybrid=hybrid))
        self.assertFalse(LocalIndex([], FakeEncoder()).search("test"))

    def test_cache_content_version_and_recovery(self):
        from semantic import cached_passage
        with tempfile.TemporaryDirectory() as cache:
            encoder = FakeEncoder()
            _, hit = cached_passage(encoder, "long", cache)
            self.assertFalse(hit)
            self.assertTrue(cached_passage(encoder, "long", cache)[1])
            file = next(Path(cache).glob("*.npy"))
            for content in (b"", b"invalid"):
                file.write_bytes(content)
                self.assertFalse(cached_passage(encoder, "long", cache)[1])
            np.save(file, np.zeros((1, 512), dtype=np.float32))
            self.assertFalse(cached_passage(encoder, "long", cache)[1])
            self.assertFalse(cached_passage(encoder, "short", cache)[1])
            encoder.cache_id = "changed"
            self.assertFalse(cached_passage(encoder, "long", cache)[1])

    def test_html_serialization(self):
        from semantic_eval import render
        page = render({"data": "</script><img src=x>"})
        self.assertNotIn("</script><img", page)
        self.assertIn("\\u003c/script>", page)

    def test_snapshot_is_consistent(self):
        from semantic_eval import ROOT, catalog, digest, load_questions, render, summarize
        data = json.loads((ROOT / "results/semantic.json").read_text(encoding="utf8"))
        self.assertEqual(data["corpus_sha256"], digest([d["text"] for d in catalog()]))
        self.assertEqual(data["questions_sha256"], digest(load_questions()))
        self.assertEqual([d["text"] for d in catalog()], [d["text"] for d in rag.corpus()])
        for mode, metrics in data["summary"]["全部"].items():
            self.assertEqual(metrics, summarize(data["rows"], mode))
        self.assertEqual(render(data), (ROOT / "semantic_lab.html").read_text(encoding="utf8"))


@unittest.skipIf(np is None, "NumPy unavailable")
class RequiredSymbolTests(unittest.TestCase):
    def test_code_boundaries_and_escaping(self):
        from semantic import symbol_matcher
        match = symbol_matcher("np.sum")
        self.assertTrue(match("调用np.sum(a)计算总和"))
        for wrong in ["npXsum", "np.summary", "np.sum_1", "othernp.sum", "NP.SUM"]:
            self.assertFalse(match(wrong))
        self.assertTrue(symbol_matcher("few-shot")("few-shot 示例"))
        for invalid in (None, "", ".*", "[", "abc..d", "a" * 81, 0, "foo bar"):
            with self.assertRaises(ValueError):
                symbol_matcher(invalid)

    def test_missing_symbol_short_circuits_inference(self):
        from semantic import LocalIndex
        idx = LocalIndex([{"text": "xrange"}], FakeEncoder())
        with patch.object(idx.encoder, "query", side_effect=AssertionError):
            self.assertEqual(idx.search("range", required_symbol="range", hybrid=True), [])

    def test_threshold_applies_to_eligible_documents(self):
        from semantic import LocalIndex
        idx = LocalIndex([{"text": "short"}, {"text": "long"}], FakeEncoder())
        self.assertEqual(idx.search("test", 1)[0]["text"], "long")
        for hybrid in (False, True):
            self.assertEqual(idx.search("test", hybrid=hybrid, required_symbol="short"), [])

    def test_filter_before_truncation_in_both_channels(self):
        from semantic import LocalIndex
        docs = [{"text": "decoy"} for _ in range(12)] + [{"text": "wanted"}]
        idx = LocalIndex(docs, FakeEncoder())
        with patch.object(idx.lexical, "search",
                          side_effect=lambda query, k: [{"_idx": i} for i in range(min(13, k))]):
            self.assertFalse(any(d["text"] == "wanted" for d in idx.search("test", 3, hybrid=True,
                                                                           min_cosine=-1)))
            hits = idx.search("test", hybrid=True, required_symbol="wanted", min_cosine=-1)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["text"], "wanted")
            self.assertEqual(hits[0]["ranks"], {"semantic": 1, "tfidf": 1})

    def test_auto_does_not_silently_ignore_constraints(self):
        with patch("bge_assets.ready", return_value=False):
            with self.assertRaisesRegex(ValueError, "required_symbol"):
                rag.retrieve("example", mode="auto", required_symbol="stack")
        with patch("bge_assets.ready", return_value=True), patch("semantic.get_index") as build:
            rag.retrieve("example", mode="hybrid", required_symbol="stack")
            build.return_value.search.assert_called_once_with(
                "example", 3, hybrid=True, required_symbol="stack")


@unittest.skipIf(np is None, "NumPy unavailable")
class PairReplayTests(unittest.TestCase):
    def setUp(self):
        import evidence_lab
        self.lab = evidence_lab
        self.snap = json.loads(evidence_lab.SNAPSHOT.read_text(encoding="utf8"))

    def test_stored_metrics_and_html_are_reproducible(self):
        pairs = self.lab.validate(self.snap)
        self.assertEqual(len(pairs), 24)
        self.assertEqual(self.lab.render(self.snap), self.lab.PAGE.read_text(encoding="utf8"))
        self.assertEqual(self.snap["metrics"]["literal"]["absent"], 0)
        self.assertEqual(self.snap["metrics"]["literal"]["present"], 12)

    def test_unanswerable_pair_is_not_scored_by_topic(self):
        pairs = [{"doc": 1, "term": "abc", "negative_term": "abc"},
                 {"doc": 2, "term": "def", "negative_term": "ghi"}]
        runs = [dict(positive=dict.fromkeys(self.lab.MODES, pos),
                     negative=dict.fromkeys(self.lab.MODES, neg))
                for pos, neg in [([2, 1], [1]), ([2], [])]]
        self.assertEqual(self.lab.metrics(pairs, runs)["hybrid"], {
            "hit1": 1, "hit3": 2, "mrr3": 0.75, "pair_success": 1,
            "false_retrievals": 1, "absent": 0, "present": 1,
        })

    def test_tampering_rejected(self):
        from copy import deepcopy
        for path, bad in [
            (("metadata", "dataset"), "changed"), (("runs", 0, "id"), 200),
            (("runs", 0, "positive", "tfidf"), [1, 1]),
            (("runs", 0, "positive", "tfidf"), [0]),
            (("runs", 0, "negative", "constrained"), [10]),
            (("metrics", "hybrid", "hit1"), 25),
            (("runs", 0, "positive"), {}),
        ]:
            with self.subTest(path=path):
                data = deepcopy(self.snap)
                entry = data
                for key in path[:-1]:
                    entry = entry[key]
                entry[path[-1]] = bad
                with self.assertRaises(ValueError):
                    self.lab.validate(data)

    def test_evidence_drift_rejected(self):
        original = json.loads(self.lab.DATA.read_text(encoding="utf8"))
        from copy import deepcopy
        for field, bad in [("id", 2), ("anchor", "no-such-anchor"),
                           ("query", "bad question"), ("negative_term", "few-shot")]:
            data = deepcopy(original)
            data["pairs"][0][field] = bad
            if field == "negative_term":
                data["pairs"][0]["negative"] = "few-shot question"
            with patch.object(self.lab, "DATA") as file:
                file.read_text.return_value = json.dumps(data)
                with self.assertRaises(ValueError):
                    self.lab.inputs()
        with patch.object(self.lab, "catalog", return_value=[]):
            with self.assertRaisesRegex(ValueError, "Corpus changed"):
                self.lab.inputs()

    def test_cli_write_and_detect_page_drift(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            self.lab, "PAGE", Path(tmp) / "page.html"
        ), patch.object(self.lab, "SNAPSHOT", Path(tmp) / "data.json"), patch.object(
            self.lab, "benchmark", return_value=self.snap
        ), patch("builtins.print"):
            with patch("sys.argv", ["evidence_lab.py", "--write"]):
                self.lab.main()
            self.assertEqual(json.loads(self.lab.SNAPSHOT.read_text(encoding="utf8")), self.snap)
            self.lab.PAGE.write_text("modified", encoding="utf8")
            with patch("sys.argv", ["evidence_lab.py", "--check"]), self.assertRaisesRegex(
                ValueError, "Report drift"
            ):
                self.lab.main()

    def test_html_escapes_dataset_text(self):
        pairs = self.lab.validate(self.snap)
        pairs[0]["query"] = "<script>alert(1)</script>"
        with patch.object(self.lab, "validate", return_value=pairs):
            html = self.lab.render(self.snap)
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>", html)

    def test_cli_entrypoint_replays_without_downloading_weights(self):
        import runpy
        with patch("sys.argv", ["evidence_lab.py", "--check"]), patch(
            "semantic.get_index", side_effect=AssertionError
        ), patch("builtins.print") as output:
            runpy.run_path(str(self.lab.ROOT / "evidence_lab.py"), run_name="__main__")
            self.assertEqual(output.call_args_list[0].args, ("ranking replay",))

    def test_replay_never_builds_index(self):
        with patch("sys.argv", ["evidence_lab.py", "--check"]), patch(
            "evidence_lab.get_index", side_effect=AssertionError
        ), patch("builtins.print"):
            self.lab.main()


@unittest.skipUnless(bge_assets.ready(), "Install local BGE assets for integration tests")
class ModelTests(unittest.TestCase):
    def test_contrastive_benchmark_with_real_encoder(self):
        import evidence_lab
        snapshot = evidence_lab.benchmark()
        evidence_lab.validate(snapshot)
        self.assertEqual(snapshot["metrics"]["constrained"]["absent"], 0)
        self.assertTrue(rag.retrieve("如何使用 np.sum", mode="hybrid", required_symbol="np.sum"))
        self.assertFalse(rag.retrieve("如何使用 np.median", mode="hybrid", required_symbol="np.median"))

    def test_live_retrieval(self):
        from semantic import get_index
        idx = get_index(rag.corpus())
        self.assertGreater(len(idx.matrix), len(idx.docs))
        self.assertIs(get_index(rag.corpus()), idx)
        for mode in ("semantic", "hybrid"):
            with rag.use_mode(mode):
                hits = rag.retrieve("RAG 的三个环节分别是什么")
                self.assertTrue(any("Retrieval" in h["text"] for h in hits))
                self.assertEqual(len({h["text"] for h in hits}), 3)
                self.assertTrue(all(h["engine"] == mode and h["source"] for h in hits))
                self.assertFalse(rag.retrieve("如何腌制四川泡菜？"))
        with self.assertRaisesRegex(ValueError, "过长"):
            idx.search("问题" * 600)

    def test_reproduce_full_benchmark(self):
        from semantic_eval import ROOT, benchmark
        measured = benchmark()
        published = json.loads((ROOT / "results/semantic.json").read_text(encoding="utf8"))
        self.assertEqual(measured["cache_hits"], len(measured["passages"]))
        self.assertEqual(measured["summary"], published["summary"])
        self.assertEqual([p["rejected"] for p in measured["probes"]],
                         [p["rejected"] for p in published["probes"]])


if __name__ == "__main__":
    unittest.main()
