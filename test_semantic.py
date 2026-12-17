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


@unittest.skipUnless(bge_assets.ready(), "Install local BGE assets for integration tests")
class ModelTests(unittest.TestCase):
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
