"""从真实切块腰斩点批量生成 S1 候选题骨架。

用法：
  python scripts/make_queries.py --config config/config.yaml
  python scripts/make_queries.py --config config/config.yaml --doc-prefix www_biteagle --out /tmp/s1_cand.yaml

生成的是**骨架**：doc 与 quote 已按原文填好（可直接过 verify_queries.py），
question 需要你按语义写清楚——这一步不能自动化，因为问题怎么问决定了这道题考的是什么。

为什么要脚本：手工找腰斩点容易凭印象编出一句"语料里没有的话"，
写出来的题看起来合理，判分时永远不命中，最后得出假结论。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from raglab.chunking import boundary_cuts, build_chunks  # noqa: E402
from raglab.config import load_config, resolve_path  # noqa: E402
from raglab.corpus import load_documents  # noqa: E402

SENT_END = "。！？!?；;\n"
# 页脚/导航/邮箱等噪声，出的题没有语义价值
JUNK = ("投递", "↗", "@", "http", "简历", "查看详情", "返回", "扫码", "上一篇", "下一篇")


def sentence_at(text: str, pos: int) -> str:
    """取出包含 pos 的完整句子（左右各扩到句末标点）。"""
    left = 0
    for i in range(pos - 1, -1, -1):
        if text[i] in SENT_END:
            left = i + 1
            break
    right = len(text)
    for i in range(pos, len(text)):
        if text[i] in SENT_END:
            right = i + 1
            break
    return text[left:right].strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--doc-prefix", default="www_biteagle", help="只处理该前缀的文档；留空处理全部")
    ap.add_argument("--min-len", type=int, default=14)
    ap.add_argument("--max-len", type=int, default=120)
    ap.add_argument("--out", default="", help="输出文件；留空则打印到终端")
    args = ap.parse_args()

    cfg = load_config(args.config)
    size = int(cfg.get("chunking", {}).get("fixed", {}).get("size", 512))
    docs = load_documents(resolve_path(cfg, "corpus_dir", "data/raw"))

    items, seen = [], set()
    for d in docs:
        if args.doc_prefix and not d.doc_id.startswith(args.doc_prefix):
            continue
        for cut in boundary_cuts(build_chunks(d.doc_id, d.text, "fixed", {"size": size}), d.text):
            sent = sentence_at(d.text, cut["end"]).lstrip("▹▸·•-— 　")
            if not (args.min_len <= len(sent) <= args.max_len):
                continue
            if any(j in sent for j in JUNK) or sent in seen:
                continue
            seen.add(sent)
            items.append((d.doc_id, sent, cut["tail"], cut["next_head"]))

    lines = [
        "# S1 候选题骨架（由 scripts/make_queries.py 自动生成）",
        "# quote 已按原文填好；question 需要你改写成「用户会怎么问」，别照抄原文用词。",
        "# 改写完务必跑：python scripts/verify_queries.py --config config/config.yaml",
        "",
    ]
    for i, (doc, sent, tail, head) in enumerate(items, 1):
        lines += [
            f"- id: s1_{i:02d}",
            "  scenario: S1_boundary",
            '  question: "TODO: 用一句口语问出这句原文的意思"',
            "  gold_evidence:",
            f"    - doc: {doc}",
            f'      quote: "{sent}"',
            f'  gold_facts: ["TODO: 一句话概括答案"]',
            f'  note: "腰斩点：「…{tail.replace(chr(10), " ").strip()}」|「{head.replace(chr(10), " ").strip()}…」"',
            "",
        ]

    text = "\n".join(lines)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"已写出 {args.out}（{len(items)} 条候选）")
    else:
        print(text)
        print(f"# 共 {len(items)} 条候选")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
