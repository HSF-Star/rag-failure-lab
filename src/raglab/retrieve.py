"""检索器：纯向量 / 混合（向量+BM25），多查询用 RRF 融合。"""
from __future__ import annotations

from typing import Dict, List, Tuple

from .chunking import Chunk
from .providers import BaseEmbedder
from .store import BM25, VectorStore


def rrf_fuse(rank_lists: List[List[str]], k: int = 60, weights: List[float] | None = None) -> List[str]:
    """Reciprocal Rank Fusion：只看排名不看分数，避免不同分数量纲不可比。"""
    agg: Dict[str, float] = {}
    for i, lst in enumerate(rank_lists):
        w = 1.0 if weights is None else weights[i]
        for rank, cid in enumerate(lst):
            agg[cid] = agg.get(cid, 0.0) + w / (k + rank + 1)
    return [cid for cid, _ in sorted(agg.items(), key=lambda x: -x[1])]


class Retriever:
    def __init__(
        self,
        chunks: List[Chunk],
        vectors,
        embedder: BaseEmbedder,
        k: int = 3,
        mode: str = "vector",
        rrf_k: int = 60,
    ):
        self.store = VectorStore(chunks, vectors)
        self.embedder = embedder
        self.k = k
        self.mode = mode
        self.rrf_k = rrf_k
        self.bm25 = BM25(chunks) if mode == "hybrid" else None

    def _one_query(self, query: str) -> Tuple[List[str], Dict[str, float]]:
        qv = self.embedder.encode([query])[0]
        vec_res = self.store.search(qv, self.k)
        vec_ids = [c.chunk_id for c, _ in vec_res]
        score_map = {c.chunk_id: s for c, s in vec_res}
        if self.mode == "vector" or self.bm25 is None:
            return vec_ids, score_map
        bm_res = self.bm25.search(query, self.k)
        bm_ids = [c.chunk_id for c, _ in bm_res]
        fused = rrf_fuse([vec_ids, bm_ids], self.rrf_k)
        return fused, score_map

    def retrieve(self, queries: List[str]) -> List[Tuple[Chunk, float]]:
        """queries 为多条（原问题 + 改写），结果按 RRF 合并后截断到 k。"""
        if not queries:
            return []
        rank_lists: List[List[str]] = []
        score_map: Dict[str, float] = {}
        for q in queries:
            ids, sm = self._one_query(q)
            rank_lists.append(ids)
            for cid, s in sm.items():
                score_map[cid] = max(score_map.get(cid, -1.0), s)
        ids = rank_lists[0] if len(rank_lists) == 1 else rrf_fuse(rank_lists, self.rrf_k)
        out: List[Tuple[Chunk, float]] = []
        for cid in ids[: self.k]:
            chunk = self.store.by_id.get(cid)
            if chunk is not None:
                out.append((chunk, score_map.get(cid, 0.0)))
        return out
