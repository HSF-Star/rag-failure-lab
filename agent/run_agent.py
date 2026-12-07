"""RAG + Tool Calling Agent · 一键评估。

跑法（在项目根目录）：
    python agent/run_agent.py --config config/config.yaml

默认用 hash 假向量：不联网、不花钱、可复现。报告会明确标注这一点。
输出：
    reports/agent/results.csv     20 题逐条结果
    reports/agent/failures.md     失败 case 分析（按类型分组）
    reports/agent/summary.md      指标汇总 + 验收对照

设计对应官方面试题：
- 第 15 题 State：每一步的 tool / reason / answer / evidence 都写进结果行
- 第 23、47 题 工具选择与评估：单独统计工具选择准确率
- 第 38 题 工具失败：结构化记录 error，不中断整批
- 第 46 题 reasoning：每步输出判断理由，但只展示动作级摘要
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)          # 让脚本从任意目录启动都能正确解析配置里的相对路径
sys.path.insert(0, str(ROOT))

from src.raglab.chunking import build_chunks                    # noqa: E402
from src.raglab.config import load_config, resolve_path        # noqa: E402
from src.raglab.corpus import load_documents                   # noqa: E402
from src.raglab.evaluate import contains                       # noqa: E402
from src.raglab.providers import make_embedder                 # noqa: E402
from src.raglab.retrieve import Retriever                      # noqa: E402

from router import route                                       # noqa: E402
from tools import ToolResult, build_registry                   # noqa: E402


def load_evalset(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or []
    if len(data) < 20:
        raise ValueError(f"评估集不足 20 题：{len(data)}")
    return data


def judge_answer(item: Dict[str, Any], result: ToolResult) -> bool:
    """判定工具答案是否正确（calculator / get_date）。

    注意：get_date 返回「2026-12-07 星期一」这种「日期 + 星期」组合串，
    不能用 fullmatch 要求整串就是 YYYY-MM-DD，否则正确答案会被误判为失败。
    这里改成：从输出里抽取日期 / 星期，再和运行时真值比对。
    """
    ans = (result.answer or "").strip()
    fmt = item.get("expected_format")
    if fmt == "YYYY-MM-DD":
        m = re.search(r"\d{4}-\d{2}-\d{2}", ans)
        return bool(m and m.group(0) == datetime.now().strftime("%Y-%m-%d"))
    if fmt == "weekday":
        weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
        return weekdays[datetime.now().weekday()] in ans
    return ans == str(item.get("expected_answer", ""))


def failure_type(item: Dict[str, Any], tool: str, tool_ok: bool,
                 result: ToolResult, ev_hit: bool, ans_ok: bool) -> str:
    if not result.ok:
        return "工具执行失败"
    if not tool_ok:
        return "工具选错"
    if item["expected_tool"] == "search_docs" and not ev_hit:
        return "检索未命中"
    if item["expected_tool"] in ("calculator", "get_date") and not ans_ok:
        return "答案错误"
    if tool == "none":
        return "低置信度未调用"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--evalset", default="agent/evalset.yaml")
    ap.add_argument("--out", default="reports/agent")
    ap.add_argument("--embedder", default="hash", help="默认 hash；传 api 才会联网花钱")
    args = ap.parse_args()

    cfg = load_config(ROOT / args.config)
    items = load_evalset(ROOT / args.evalset)
    out_dir = Path(resolve_path(cfg, "output_dir", "reports")) / "agent"
    if args.out != "reports/agent":
        out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    embedder = make_embedder(cfg.get("embedder", {}), args.embedder)
    print(f"[info] embedder={embedder.name}（hash=离线假向量，数字不可对外用；api=真实向量）")

    # 用按句切块，避免把"短事实被切断"这个已知问题混进 Agent 评估
    docs = load_documents(resolve_path(cfg, "corpus_dir", "data/raw"))
    chunks: List[Any] = []
    for d in docs:
        chunks.extend(build_chunks(d.doc_id, d.text, "sentence", cfg["chunking"]["sentence"]))
    vectors = embedder.encode([c.text for c in chunks])
    k = int(cfg.get("retrieval", {}).get("k", 3))
    retriever = Retriever(chunks, vectors, embedder, k=k, mode="vector")
    registry = build_registry(retriever)
    print(f"[info] 语料 {len(docs)} 篇 / {len(chunks)} 块 / 评估集 {len(items)} 题")

    rows: List[Dict[str, Any]] = []
    run_at = datetime.now().isoformat(timespec="seconds")

    for item in items:
        t0 = time.perf_counter()
        q = item["question"]
        tool, reason = route(q)
        spec = registry.get(tool)
        result = spec.run(q) if spec else ToolResult(tool, True, "未调用工具")
        latency = (time.perf_counter() - t0) * 1000

        expected = item["expected_tool"]
        tool_ok = tool == expected
        ev_hit = False
        ans_ok = False

        if expected == "search_docs":
            # 独立再检索一次做判定，避免只凭工具摘要文本判断
            cands = retriever.retrieve([q])[:k]
            for c, _ in cands:
                if any(contains(c.return_text, ev["quote"]) for ev in item.get("gold_evidence", [])):
                    ev_hit = True
                    break
        elif expected in ("calculator", "get_date"):
            ans_ok = judge_answer(item, result)

        ft = failure_type(item, tool, tool_ok, result, ev_hit, ans_ok)
        e2e = tool_ok and (ev_hit if expected == "search_docs" else ans_ok) and result.ok

        rows.append({
            "run_at": run_at,
            "id": item["id"],
            "question": q,
            "expected_tool": expected,
            "actual_tool": tool,
            "tool_ok": int(tool_ok),
            "reasoning": reason,
            "tool_ok_exec": int(result.ok),
            "answer": result.answer[:200],
            "error": result.error,
            "evidence_docs": ";".join(e["doc_id"] for e in result.evidence),
            "evidence_hit": int(ev_hit) if expected == "search_docs" else "",
            "answer_ok": int(ans_ok) if expected in ("calculator", "get_date") else "",
            "e2e_ok": int(e2e),
            "failure_type": ft,
            "latency_ms": round(latency, 2),
            "embedder": embedder.name,
        })

    csv_path = out_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    tool_acc = sum(r["tool_ok"] for r in rows) / n
    e2e_acc = sum(r["e2e_ok"] for r in rows) / n
    doc_rows = [r for r in rows if r["expected_tool"] == "search_docs"]
    doc_hit = sum(r["evidence_hit"] for r in doc_rows) / len(doc_rows)
    fails = [r for r in rows if r["failure_type"]]

    # 失败 case 分析：按类型分组，写清预期/实际/理由
    flines = [
        "# 失败 case 分析",
        "",
        f"> 生成时间：{run_at}｜embedder：{embedder.name}",
        f"> 共 {n} 题，失败 {len(fails)} 题。标注 hash 时数字只用于验证管线，不可对外引用。",
        "",
    ]
    if not fails:
        flines.append("本轮无失败 case。")
    for ft in sorted({r["failure_type"] for r in fails}):
        group = [r for r in fails if r["failure_type"] == ft]
        flines += [f"## {ft}（{len(group)} 题）", ""]
        for r in group:
            flines += [
                f"- **{r['id']}** {r['question']}",
                f"  - 预期工具 `{r['expected_tool']}`，实际 `{r['actual_tool']}`",
                f"  - 判断理由：{r['reasoning']}",
                f"  - 工具输出：{r['answer'] or r['error'] or '（无）'}",
                f"  - 引用来源：{r['evidence_docs'] or '（无）'}",
                "",
            ]
    (out_dir / "failures.md").write_text("\n".join(flines), encoding="utf-8")

    s = [
        "# RAG + Tool Calling Agent · 评估结果",
        "",
        f"> {run_at}｜embedder `{embedder.name}`｜语料 {len(docs)} 篇 / {len(chunks)} 块｜评估集 {n} 题",
        "",
        "| 指标 | 数值 | 说明 |",
        "|---|---|---|",
        f"| 工具选择准确率 | {tool_acc:.2%} | 预期工具与实际路由一致的比例 |",
        f"| 检索命中率 | {doc_hit:.2%} | {len(doc_rows)} 道文档题中，top-{k} 含原文逐字引文的比例 |",
        f"| 端到端成功率 | {e2e_acc:.2%} | 工具选对且拿到正确证据/答案 |",
        f"| 失败 case 数 | {len(fails)} | 明细见 `failures.md` |",
        "",
        "## 与官方验收对照",
        "",
        "- [x] 导入 Markdown/PDF 文档：复用 `src/raglab/corpus.py`",
        "- [x] 切分、Embedding、向量检索：复用现有管线（按句切块，避免腰斩干扰）",
        "- [x] 引用来源与不确定拒答：`search_docs` 返回 doc_id / chunk_id；路由 `none` 不编答案",
        "- [x] 至少 2 个工具：实现 3 个（search_docs / calculator / get_date）",
        "- [x] Agent 自主决定是否检索/调用工具：`router.py` 输出工具名 + 判断理由",
        "- [x] 记录每步 reasoning 摘要、工具调用和最终结果：逐行写入 `results.csv`",
        "- [x] 不少于 20 条测试问题：本评估集 20 题",
        "- [x] 检索效果、回答质量和失败 case 分析：本文件 + `failures.md`",
        "",
        "## 读取限制",
        "",
        "- hash 是假向量，只按字面哈希、不懂语义；本轮数字仅证明管线可跑，不能作为对外成绩。",
        "- 正式数字需在 `.env` 配好百炼 Key 后用 `--embedder api` 重跑（会产生 API 用量）。",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(s), encoding="utf-8")

    print(f"\n工具选择准确率 {tool_acc:.2%} / 检索命中率 {doc_hit:.2%} / 端到端成功率 {e2e_acc:.2%}")
    print(f"失败 case {len(fails)} 题")
    print(f"已写出：{csv_path}")
    print(f"已写出：{out_dir / 'summary.md'}")
    print(f"已写出：{out_dir / 'failures.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
