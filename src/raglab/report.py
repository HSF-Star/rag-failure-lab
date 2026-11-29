"""从 results.csv 生成 markdown 报告（含分场景表与消融对比）。"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

from .evaluate import aggregate

SCENARIO_LABEL = {
    "S0_baseline": "S0 基线（对照）",
    "S1_boundary": "S1 切块腰斩",
    "S2_lexical_gap": "S2 词汇鸿沟",
    "S3_multihop": "S3 跨块多跳",
}


def _read(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_report(results_csv: str, out_md: str) -> str:
    rows = _read(results_csv)
    if not rows:
        raise ValueError("results.csv 为空")
    agg = aggregate(rows)

    variants = list(agg.keys())
    scenarios = sorted({r["scenario"] for r in rows})
    n_q = len({r["query_id"] for r in rows})
    meta = rows[0]

    lines: List[str] = []
    lines.append("# 朴素 RAG 失效实验报告\n")
    lines.append("## 1. 实验配置\n")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| 运行时间 | {meta['run_at']} |")
    emb_label = str(meta["embedder"])
    emb_suffix = " ⚠️ 调试用·无语义" if "hash" in emb_label else ""
    lines.append(f"| Embedding | `{emb_label}`{emb_suffix} |")
    lines.append(f"| Query 数 | {n_q} |")
    lines.append(f"| 对照组 | {', '.join(variants)} |")
    lines.append(f"| 检索 k | {meta['k']} |")
    lines.append("")

    lines.append("## 2. 总体指标\n")
    lines.append("| 变体 | Recall@k | MRR | 多跳全覆盖率 |")
    lines.append("|---|---|---|---|")
    for v in variants:
        d = agg[v]
        cov = d.get("full_coverage")
        cov_s = f"{cov:.2%}" if isinstance(cov, float) else "—"
        lines.append(f"| {v} | {d['recall@k']:.2%} | {d['mrr']:.4f} | {cov_s} |")
    lines.append("")

    lines.append("## 3. 分场景 Recall@k（核心表）\n")
    header = "| 变体 | " + " | ".join(SCENARIO_LABEL.get(s, s) for s in scenarios) + " |"
    lines.append(header)
    lines.append("|" + "---|" * (len(scenarios) + 1))
    for v in variants:
        cells = [str(agg[v].get(s, "—")) for s in scenarios]
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    lines.append("")

    # ---- 健康检查：S0 是"管线是否正常"的对照组 ----
    s0_rates = {}
    for v in variants:
        cell = str(agg[v].get("S0_baseline", "0/0"))
        try:
            a, b = cell.split("/")
            s0_rates[v] = (int(a), int(b))
        except ValueError:
            s0_rates[v] = (0, 0)
    best_v, (best_hit, best_n) = max(
        s0_rates.items(), key=lambda kv: (kv[1][0] / kv[1][1]) if kv[1][1] else 0
    ) if s0_rates else ("—", (0, 0))
    best_rate = best_hit / best_n if best_n else 0.0
    is_debug = "hash" in str(meta.get("embedder", ""))

    lines.append("### 3.1 健康检查（先看这一节）\n")
    if best_rate >= 1.0:
        lines.append("✅ 基线题（S0）全部命中，说明语料、标注与评测链路正常，"
                     "S1/S2/S3 的差异可以归因于检索策略本身。\n")
    elif is_debug:
        lines.append(
            f"⚠️ 当前 Embedding 为 `{meta.get('embedder')}`（调试用的哈希向量，**没有语义能力**），"
            f"S0 最高只有 {best_hit}/{best_n}（变体 {best_v}），属预期现象。"
        )
        lines.append("**这一组数字不能写进结论、也不能发给任何人。**请换成真实 embedding 后重跑。\n")
    else:
        lines.append(
            f"❌ S0 最高仅 {best_hit}/{best_n}（变体 {best_v}）。**先别解释 S1/S2/S3**，按顺序排查："
            "① gold 引文是否被清洗改动（跑 scripts/verify_queries.py）；"
            "② 切块是否把答案整句切断；③ embedding 是否返回异常/重复向量（跑 python run.py check）；"
            "④ 语料里是否出现了同一事实的重复段落导致排序被稀释。\n"
        )

    lines.append("## 4. 消融对比（相对 naive）\n")
    base = agg.get("naive", {}).get("recall@k")
    if isinstance(base, float):
        lines.append("| 变体 | Recall@k | 相对 naive |")
        lines.append("|---|---|---|")
        for v in variants:
            r = agg[v]["recall@k"]
            delta = r - base
            lines.append(f"| {v} | {r:.2%} | {delta:+.2%} |")
    else:
        lines.append("_未找到名为 `naive` 的基线变体，无法计算增量。_")
    lines.append("")

    lines.append("## 5. 失败案例（从 naive 的未命中里挑 3 条，手工补原因分析）\n")
    misses = [r for r in rows if r["variant"] == "naive" and r["hit"] == "0"]
    if not misses:
        lines.append("_naive 全部命中——语料太小或问题太简单，实验缺乏区分度，建议加大语料与问题难度。_")
    else:
        lines.append("| query_id | 场景 | 问题 | 召回 top_ids |")
        lines.append("|---|---|---|---|")
        for r in misses[:8]:
            lines.append(f"| {r['query_id']} | {r['scenario']} | {r['question']} | `{r['top_ids']}` |")
        lines.append("\n> 每条请补：期望证据原文、实际召回为何失败、改进后是否命中。参考 `reports/cases/` 模板。")
    lines.append("")

    lines.append("## 6. 结论与局限\n")
    lines.append("**待填（用设计手册 §7.1 的句式，每个结论后跟一个数字）**\n")
    lines.append("**局限（至少写三条）**：")
    lines.append("1. 语料规模有限（约 X 字），结论不能外推到其他领域")
    lines.append("2. 只评检索、未严格评生成，存在召回正确但生成仍出错的可能")
    lines.append("3. query 集由本人构造，n 较小，统计置信度有限\n")

    out = Path(out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"已写出：{out}")
    return str(out)
