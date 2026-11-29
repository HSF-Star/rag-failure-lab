"""编排：语料 -> 切块 -> 向量化 -> 多组对照 -> 逐条结果。"""
from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from .chunking import Chunk, boundary_cuts, build_chunks
from .config import resolve_path
from .corpus import corpus_stats, load_documents
from .evaluate import score_one
from .improve import HeuristicReranker, LLMReranker, QueryRewriter
from .providers import BaseEmbedder, make_embedder, make_llm
from .retrieve import Retriever


def load_queries(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"query 文件不存在：{p}\n请先 cp data/queries/queries.example.yaml data/queries/queries.yaml 并重写"
        )
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or []
    if not isinstance(data, list) or not data:
        raise ValueError("queries.yaml 必须是非空列表")
    for q in data:
        if not q.get("id") or not q.get("question") or not q.get("gold_evidence"):
            raise ValueError(f"query 缺少必填字段：{q}")
    return data


def build_indices(cfg: Dict[str, Any], embedder: BaseEmbedder) -> Tuple[Dict[str, Tuple[List[Chunk], Any]], Dict]:
    """按配置里出现的切块方法各建一份索引（同一切块复用，避免重复 embedding）。"""
    docs = load_documents(resolve_path(cfg, "corpus_dir", "data/raw"))
    stats = corpus_stats(docs)

    methods = {v.get("chunking", "fixed") for v in cfg.get("variants", [])} or {"fixed"}
    ch_cfg = cfg.get("chunking", {})

    indices: Dict[str, Tuple[List[Chunk], Any]] = {}
    for m in methods:
        chunks: List[Chunk] = []
        cut_count = 0
        for d in docs:
            doc_chunks = build_chunks(d.doc_id, d.text, m, ch_cfg.get(m, {}))
            chunks.extend(doc_chunks)
            if m == "fixed":
                # 必须按单篇文本判断，用全文拼接口径会把上一篇的结尾接到下一篇开头
                cut_count += len(boundary_cuts(doc_chunks, d.text))
        if not chunks:
            raise ValueError(f"切块方法 {m} 产生了 0 个块")
        vectors = embedder.encode([c.text for c in chunks])
        indices[m] = (chunks, vectors)
        stats[f"chunks::{m}"] = len(chunks)
        stats[f"avg_chunk_chars::{m}"] = round(
            sum(len(c.text) for c in chunks) / len(chunks), 1
        )
        if m == "fixed":
            stats["boundary_cuts::fixed"] = cut_count
    return indices, stats


def run(cfg: Dict[str, Any], embedder_override: str | None = None) -> str:
    embedder = make_embedder(cfg.get("embedder", {}), embedder_override)
    llm = make_llm(cfg.get("llm", {}))
    rewriter = QueryRewriter(llm, n=3)
    if not rewriter.enabled:
        print("[warn] LLM 不可用：rewrite 变体会自动降级为不改写（请在报告里注明）")

    queries = load_queries(resolve_path(cfg, "queries_file", "data/queries/queries.yaml"))
    indices, stats = build_indices(cfg, embedder)

    print("语料统计：")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    rows: List[Dict[str, Any]] = []
    run_at = datetime.now().isoformat(timespec="seconds")
    rerankers = {
        "heuristic": HeuristicReranker(),
        "llm": LLMReranker(llm),
    }

    for variant in cfg.get("variants", []):
        name = variant["name"]
        chunk_method = variant.get("chunking", "fixed")
        chunks, vectors = indices[chunk_method]
        k = int(variant.get("k", cfg.get("retrieval", {}).get("k", 3)))
        retriever = Retriever(
            chunks, vectors, embedder, k=k,
            mode=variant.get("retrieval", "vector"),
            rrf_k=int(cfg.get("retrieval", {}).get("rrf_k", 60)),
        )
        reranker = rerankers.get(variant.get("rerank", "none"))
        keep = int(variant.get("rerank_keep", k))

        for q in queries:
            t0 = time.perf_counter()
            qs = rewriter.rewrite(q["question"]) if variant.get("rewrite") == "llm" else [q["question"]]
            cands = retriever.retrieve(qs)
            if reranker is not None:
                cands = reranker.rerank(q["question"], cands, keep=keep)
            top = cands[:k] if reranker is None else cands
            latency = (time.perf_counter() - t0) * 1000

            sc = score_one([c for c, _ in top], q["gold_evidence"], k, q.get("scenario", "S0_baseline"))
            rows.append({
                "run_at": run_at,
                "variant": name,
                "query_id": q["id"],
                "scenario": q.get("scenario", "S0_baseline"),
                "question": q["question"],
                "n_queries_used": len(qs),
                "top_ids": ";".join(c.chunk_id for c, _ in top),
                "top1_score": round(top[0][1], 4) if top else 0.0,
                "hit": int(sc["hit"]),
                "first_hit_rank": int(sc["first_hit_rank"]),
                "mrr": sc["mrr"],
                "coverage": sc["coverage"],
                "n_evidence": sc["n_evidence"],
                "latency_ms": round(latency, 1),
                "embedder": embedder.name,
                "chunk_method": chunk_method,
                "k": k,
            })
        print(f"[ok] variant={name} queries={len(queries)}")

    out_dir = Path(resolve_path(cfg, "output_dir", "reports") or "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n已写出：{csv_path}（{len(rows)} 行）")
    return str(csv_path)
