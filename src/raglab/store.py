"""向量库（numpy 暴力检索）与 BM25（中文字 bigram，无需分词依赖）。"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

from .chunking import Chunk


class VectorStore:
    def __init__(self, chunks: List[Chunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError(f"chunks({len(chunks)}) 与 vectors({len(vectors)}) 数量不一致")
        self.chunks = chunks
        self.vectors = vectors
        self.by_id: Dict[str, Chunk] = {c.chunk_id: c for c in chunks}

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, qvec: np.ndarray, k: int = 3) -> List[Tuple[Chunk, float]]:
        if len(self.chunks) == 0:
            return []
        scores = self.vectors @ qvec.astype(np.float32)
        k = min(k, len(self.chunks))
        idx = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in idx]


class BM25:
    """中文字 bigram 版 BM25，避免引入分词库。"""

    def __init__(self, chunks: List[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tokenized = [self.tokenize(c.return_text) for c in chunks]
        self.doc_len = [len(t) for t in self.tokenized]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.df: Dict[str, int] = {}
        for toks in self.tokenized:
            for t in set(toks):
                self.df[t] = self.df.get(t, 0) + 1
        self.n_docs = len(chunks)
        self._tf = [Counter(t) for t in self.tokenized]

    @staticmethod
    def tokenize(text: str) -> List[str]:
        s = re.sub(r"\s+", "", text or "")
        if not s:
            return []
        if len(s) == 1:
            return [s]
        return [s[i : i + 2] for i in range(len(s) - 1)]

    def _idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 3) -> List[Tuple[Chunk, float]]:
        terms = list(dict.fromkeys(self.tokenize(query)))
        if not terms or not self.chunks:
            return []
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for i, tf in enumerate(self._tf):
            dl = self.doc_len[i] or 1
            denom_norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                s += self._idf(t) * f * (self.k1 + 1) / (f + denom_norm)
            scores[i] = s
        k = min(k, self.n_docs)
        idx = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in idx]
