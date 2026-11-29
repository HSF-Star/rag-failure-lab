"""评测指标：Recall@k、MRR、多跳全覆盖率。

核心设计：gold 用「原文逐字片段」标注，不依赖 chunk_id。
判断命中的方式是「召回的块里是否包含该片段」——切块策略变了也不用重新标注。
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

from .chunking import Chunk


def norm(s: str) -> str:
    """去空白 + 全角转半角常用符号，降低匹配误差。"""
    s = (s or "").replace("\u3000", " ")
    s = s.replace("（", "(").replace("）", ")").replace("，", ",").replace("：", ":")
    return re.sub(r"\s+", "", s)


def contains(haystack: str, needle: str) -> bool:
    n = norm(needle)
    return bool(n) and n in norm(haystack)


def evidence_ranks(chunks: Sequence[Chunk], evidences: List[dict]) -> List[int]:
    """对每个 gold evidence，返回它第一次出现的排名（1-based）；未召回返回 0。"""
    ranks: List[int] = []
    for ev in evidences:
        quote = ev.get("quote", "")
        doc = ev.get("doc")
        rank = 0
        for i, c in enumerate(chunks, start=1):
            if doc and c.doc_id != doc:
                continue
            if contains(c.return_text, quote):
                rank = i
                break
        ranks.append(rank)
    return ranks


def score_one(
    chunks: Sequence[Chunk],
    evidences: List[dict],
    k: int,
    scenario: str,
) -> Dict[str, float]:
    ranks = evidence_ranks(chunks[:k], evidences)
    hit = 1.0 if any(r > 0 for r in ranks) else 0.0
    positive = [r for r in ranks if r > 0]
    first = min(positive) if positive else 0
    mrr = 1.0 / first if first else 0.0
    coverage = (len(positive) / len(ranks)) if ranks else 0.0
    return {
        "hit": hit,
        "first_hit_rank": first,
        "mrr": round(mrr, 4),
        "coverage": round(coverage, 4),
        "n_evidence": len(ranks),
        "is_multihop": 1.0 if scenario == "S3_multihop" else 0.0,
    }


def aggregate(rows: List[Dict]) -> Dict[str, Dict[str, float]]:
    """按 variant 汇总，并给每个 variant 输出分场景指标。"""
    out: Dict[str, Dict[str, float]] = {}
    for r in rows:
        v = r["variant"]
        s = r["scenario"]
        out.setdefault(v, {})
        out[v].setdefault("_n", 0)
        out[v]["_n"] += 1
        out[v]["recall@k"] = out[v].get("recall@k", 0.0) + float(r["hit"])
        out[v]["mrr"] = out[v].get("mrr", 0.0) + float(r["mrr"])
        if r["scenario"] == "S3_multihop":
            out[v]["full_coverage"] = out[v].get("full_coverage", 0.0) + float(r["coverage"])
        key = f"{s}::hit"
        out[v][key] = out[v].get(key, 0.0) + float(r["hit"])
        key_n = f"{s}::n"
        out[v][key_n] = out[v].get(key_n, 0.0) + 1

    for v, d in out.items():
        n = d.get("_n", 1) or 1
        d["recall@k"] = round(d.get("recall@k", 0.0) / n, 4)
        d["mrr"] = round(d.get("mrr", 0.0) / n, 4)
        n_mh = d.get("S3_multihop::n", 0)
        if n_mh:
            d["full_coverage"] = round(d.get("full_coverage", 0.0) / n_mh, 4)
        for key in list(d.keys()):
            if key.endswith("::hit"):
                sc = key[: -len("::hit")]
                cnt = d.get(f"{sc}::n", 1) or 1
                d[sc] = f"{int(d[key])}/{int(cnt)}"
                del d[key]
            elif key.endswith("::n") and not key.startswith("S3"):
                del d[key]
    return out
