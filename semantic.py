"""Offline BGE passage retrieval and rank fusion. No document text leaves the process."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
import threading
from pathlib import Path

import numpy as np

import bge_assets
from vector_store import VectorStore

PREFIX = "为这个句子生成表示以用于检索相关文章："
MAX_TOKENS = 512
OVERLAP = 64
WIDTH = 512
CANDIDATES = 10
RRF_K = 60
MIN_COSINE = 0.40  # Development threshold on this corpus, not an answerability score.


class Encoder:
    """Encode one window at a time to avoid dynamic INT8 batch-size effects."""

    def __init__(self, root=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = root or bge_assets.directory()
        bge_assets.verify(root)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(root / "model_quantized.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS, stride=OVERLAP)
        self.cache_id = f"{bge_assets.REVISION}-{ort.__version__}-{MAX_TOKENS}-{OVERLAP}-cls-v1"

    def _embed(self, part):
        inputs = {name: np.asarray([values], dtype=np.int64) for name, values in [
            ("input_ids", part.ids), ("attention_mask", part.attention_mask),
            ("token_type_ids", part.type_ids)]}
        vec = self.session.run(["last_hidden_state"], inputs)[0][0, 0, :]
        length = np.linalg.norm(vec)
        if not np.isfinite(length) or length == 0:
            raise ValueError("Invalid model output")
        return vec / length

    def passage(self, text):
        tokenized = self.tokenizer.encode(text)
        return np.stack([self._embed(p) for p in [tokenized, *tokenized.overflowing]])

    def query(self, text):
        tokenized = self.tokenizer.encode(PREFIX + text)
        if tokenized.overflowing:
            raise ValueError("查询过长，请拆成更短的问题。")
        return self._embed(tokenized)


def cached_passage(encoder, text, directory):
    if directory is None:
        return encoder.passage(text), False
    key = hashlib.sha256((encoder.cache_id + "\0" + text).encode("utf8")).hexdigest()
    file = Path(directory) / (key + ".npy")
    try:
        values = np.load(file, allow_pickle=False)
        if (values.ndim == 2 and values.dtype == np.float32 and values.shape[1] == WIDTH
                and len(values) and np.isfinite(values).all()
                and np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4)):
            return values, True
    except (OSError, ValueError, EOFError, AttributeError):
        pass
    values = encoder.passage(text)
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
            partial = Path(tmp) / file.name
            np.save(partial, values, allow_pickle=False)
            partial.replace(file)
    except OSError:
        pass  # Read-only deployments can still use the in-memory matrix.
    return values, False


def rank_fusion(dense, lexical, k=RRF_K):
    """Return (document ID, fused score, ranks). Ties favor semantic rank."""
    if k <= 0:
        raise ValueError("RRF k must be positive")
    scores, ranks = {}, {}
    for channel, indices in (("semantic", dense), ("tfidf", lexical)):
        for rank, idx in enumerate(dict.fromkeys(indices), 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(idx, {})[channel] = rank
    ids = sorted(scores, key=lambda i: (-scores[i], ranks[i].get("semantic", float("inf")), i))
    return [(i, scores[i], ranks[i]) for i in ids]


def symbol_matcher(symbol):
    """Match a literal, case-sensitive code name embedded in Chinese prose."""
    if not isinstance(symbol, str) or not 1 <= len(symbol) <= 80 or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_]*(?:[.-][A-Za-z0-9_]+)*", symbol
    ):
        raise ValueError("required_symbol must be a code name, e.g. np.sum")
    return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(symbol) + r"(?![A-Za-z0-9_])").search


class LocalIndex:
    def __init__(self, docs, encoder, cache=None):
        self.docs = [dict(d) for d in docs]
        self.encoder = encoder
        self.lexical = VectorStore()
        self.lexical.add(self.docs)
        self.reused = 0
        parts, parents = [], []
        for i, d in enumerate(self.docs):
            vectors, hit = cached_passage(encoder, d["text"], cache)
            self.reused += int(hit)
            parts.append(vectors)
            parents.extend([i] * len(vectors))
        self.parents = np.asarray(parents, dtype=np.int64)
        self.matrix = np.vstack(parts) if parts else np.empty((0, WIDTH), dtype=np.float32)

    def search(self, query, top_k=3, *, hybrid=False, min_cosine=MIN_COSINE, required_symbol=None):
        if top_k <= 0 or not self.docs or not query.strip():
            return []
        eligible = None
        if required_symbol is not None:
            match = symbol_matcher(required_symbol)
            eligible = {i for i, doc in enumerate(self.docs) if match(doc["text"])}
            if not eligible:
                return []
        # Return each original passage only once, using its best overlapping window.
        raw = self.matrix @ self.encoder.query(query.strip())
        scores = np.full(len(self.docs), -np.inf, dtype=np.float32)
        np.maximum.at(scores, self.parents, raw)
        best = np.argsort(-scores, kind="stable").tolist()
        if eligible is not None:
            best = [i for i in best if i in eligible]
        if scores[best[0]] < min_cosine:
            return []
        if not hybrid:
            return [dict(self.docs[i], score=round(float(scores[i]), 6), engine="semantic")
                    for i in best[:top_k]]
        n = max(top_k, CANDIDATES)
        # Filter before truncation so an eligible passage below the global cutoff survives.
        pool = self.lexical.search(query, len(self.docs) if eligible is not None else n)
        lexical = [r["_idx"] for r in pool if eligible is None or r["_idx"] in eligible][:n]
        order = rank_fusion(best[:n], lexical)
        return [dict(self.docs[i], score=round(score, 9), ranks=ranks,
                     cosine=round(float(scores[i]), 6), engine="hybrid")
                for i, score, ranks in order[:top_k]]


_lock = threading.Lock()
_active = None


def get_index(items):
    """Build once per corpus revision, with atomic publication for concurrent readers."""
    global _active
    root = bge_assets.directory()
    cache = Path(os.getenv("BGE_CACHE_DIR") or Path(__file__).parent / ".semantic-cache")
    with _lock:
        if _active is not None:
            old_root, old_cache, index = _active
            if root == old_root and cache == old_cache and items == index.docs:
                return index
        index = LocalIndex(items, Encoder(root), cache)
        _active = (root, cache, index)
        return index
