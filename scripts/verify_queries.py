"""校验 queries.yaml 里的 gold 引文是否逐字存在于指定文档。

这是整个实验的质量闸门：如果 gold 引文在语料里根本不存在，
算出来的 Recall@k 全是假的（相当于自己出题自己判错）。

用法：
  python scripts/verify_queries.py --config config/config.yaml
  python scripts/verify_queries.py --config config/config.yaml --show-context

退出码：0 全部通过；1 有缺失或结构错误。
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from raglab.config import load_config, resolve_path  # noqa: E402
from raglab.corpus import load_documents  # noqa: E402
from raglab.evaluate import norm  # noqa: E402

VALID_SCENARIOS = {"S0_baseline", "S1_boundary", "S2_lexical_gap", "S3_multihop"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--show-context", action="store_true", help="打印缺失引文附近的原文，方便修正")
    args = ap.parse_args()

    cfg = load_config(args.config)
    docs = {d.doc_id: d.text for d in load_documents(resolve_path(cfg, "corpus_dir", "data/raw"))}
    qpath = resolve_path(cfg, "queries_file", "data/queries/queries.yaml")
    queries = yaml.safe_load(Path(qpath).read_text(encoding="utf-8")) or []

    problems = []
    ids = Counter()
    scen = Counter()
    for q in queries:
        qid = q.get("id", "<无 id>")
        ids[qid] += 1
        s = q.get("scenario", "")
        scen[s] += 1
        if s not in VALID_SCENARIOS:
            problems.append(f"{qid}: scenario 非法「{s}」")
        if not q.get("question"):
            problems.append(f"{qid}: question 为空")
        evs = q.get("gold_evidence") or []
        if not evs:
            problems.append(f"{qid}: 没有 gold_evidence")
        if s == "S3_multihop" and len(evs) < 2:
            problems.append(f"{qid}: S3 多跳题应至少 2 条 evidence，当前 {len(evs)} 条")
        for i, ev in enumerate(evs, 1):
            doc = ev.get("doc")
            quote = ev.get("quote", "")
            if doc not in docs:
                problems.append(f"{qid} 第{i}条: doc「{doc}」不存在")
                continue
            if norm(quote) not in norm(docs[doc]):
                problems.append(f"{qid} 第{i}条: 引文不在 {doc} 中 -> 「{quote}」")
                if args.show_context:
                    head = norm(quote)[:6]
                    body = docs[doc]
                    idx = body.find(head)
                    if idx >= 0:
                        print(f"    原文附近: ...{body[max(0, idx - 40):idx + 80]}...")
                    else:
                        print(f"    连前 6 字「{head}」都没找到，说明这句是改写过的")

    dup = [k for k, v in ids.items() if v > 1]
    if dup:
        problems.append(f"id 重复: {dup}")

    print("== 题集概况 ==")
    print(f"  总数: {len(queries)}")
    for k in ["S0_baseline", "S1_boundary", "S2_lexical_gap", "S3_multihop"]:
        print(f"  {k:16s}: {scen.get(k, 0)}")
    print(f"  涉及文档: {len({ev.get('doc') for q in queries for ev in q.get('gold_evidence', [])})} 篇")

    if problems:
        print(f"\n[未通过] 发现 {len(problems)} 个问题：")
        for p in problems:
            print("  -", p)
        return 1

    print("\n[通过] 所有 gold 引文都能在语料中逐字找到。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
