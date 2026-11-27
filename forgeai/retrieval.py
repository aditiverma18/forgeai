"""Hybrid retrieval: Okapi BM25 (pure Python) + optional dense embeddings, fused with
weighted reciprocal-rank fusion. Degrades to BM25-only (and records it) when no
embedding model is reachable."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .docs import Chunk
from .textutil import tokenize


class BM25:
    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(t) for t in corpus_tokens]
        self.lens = [len(t) for t in corpus_tokens]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(corpus_tokens)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tfs, self.lens):
            s = 0.0
            for q in query_tokens:
                f = tf.get(q)
                if not f:
                    continue
                s += self.idf.get(q, 0.0) * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out.append(s)
        return out


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class Retriever:
    def __init__(self, chunks: list[Chunk], embed_fn: Callable[[list[str]], list | None] | None = None,
                 mode: str = "hybrid"):
        if not chunks:
            raise ValueError("retriever needs at least one chunk")
        self.chunks = chunks
        self.bm25 = BM25([tokenize(c.text) for c in chunks])
        self.embed_fn = embed_fn
        self.matrix = None
        self.effective_mode = "bm25"
        if mode in ("hybrid", "dense") and embed_fn is not None:
            vecs = embed_fn([c.text for c in chunks])
            if vecs and all(v is not None for v in vecs):
                m = np.asarray(vecs, dtype=np.float32)
                self.matrix = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)
                self.effective_mode = mode
        self.requested_mode = mode

    def _bm25_ranking(self, query: str) -> list[int]:
        sc = self.bm25.scores(tokenize(query))
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        return [i for i in order if sc[i] > 0]

    def _dense_ranking(self, query: str) -> list[int]:
        if self.matrix is None or self.embed_fn is None:
            return []
        q = self.embed_fn([query])
        if not q or q[0] is None:
            return []
        v = np.asarray(q[0], dtype=np.float32)
        v = v / (np.linalg.norm(v) + 1e-9)
        sims = self.matrix @ v
        return list(np.argsort(-sims))

    def search(self, query: str, top_k: int = 5, bm25_weight: float = 0.5,
               extra_queries: list[str] | None = None, k_rrf: int = 60) -> list[Hit]:
        queries = [query] + [q for q in (extra_queries or []) if q and q.strip()]
        fused: dict[int, float] = {}
        best_b: dict[int, int] = {}
        best_d: dict[int, int] = {}
        w_b = bm25_weight if self.effective_mode == "hybrid" else (1.0 if self.effective_mode == "bm25" else 0.0)
        w_d = 1.0 - w_b
        for qi, q in enumerate(queries):
            qw = 1.0 if qi == 0 else 0.6       # expansions count, but less than the original
            if w_b > 0:
                for r, i in enumerate(self._bm25_ranking(q)):
                    fused[i] = fused.get(i, 0.0) + qw * w_b / (k_rrf + r + 1)
                    best_b[i] = min(best_b.get(i, 10**9), r + 1)
            if w_d > 0:
                for r, i in enumerate(self._dense_ranking(q)):
                    fused[int(i)] = fused.get(int(i), 0.0) + qw * w_d / (k_rrf + r + 1)
                    best_d[int(i)] = min(best_d.get(int(i), 10**9), r + 1)
        order = sorted(fused, key=lambda i: -fused[i])[:top_k]
        return [Hit(self.chunks[i], round(fused[i], 6), best_b.get(i), best_d.get(i)) for i in order]

    def rank_of(self, query: str, predicate: Callable[[Chunk], bool], depth: int = 40,
                bm25_weight: float = 0.5, extra_queries: list[str] | None = None) -> int | None:
        """1-based rank of the first chunk satisfying predicate, or None if not in top `depth`."""
        for r, h in enumerate(self.search(query, depth, bm25_weight, extra_queries), start=1):
            if predicate(h.chunk):
                return r
        return None
