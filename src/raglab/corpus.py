"""语料加载与清洗。

约定：data/raw/*.md 或 *.txt，每篇第一行可为 `# 来源: <url>`。
doc_id 取文件名（不含扩展名）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    source: str = ""


# 网页噪声行：导航、按钮、二维码提示等
_NOISE_PATTERNS = [
    r"^\s*[▍▎■□●○◆◇\-—]\s*",          # 装饰性项目符号
    r"扫码.*$",
    r"点击.*(查看|阅读原文).*$",
    r"^关注.*公众号.*$",
    r"^\s*上一篇.*$",
    r"^\s*下一篇.*$",
    r"^\s*分享到.*$",
    r"^\s*返回顶部.*$",
]
_NOISE_RE = re.compile("|".join(_NOISE_PATTERNS))

# 清洗用：仅用于统计与检索时的空白压缩，不改动原文语义
_MULTI_WS = re.compile(r"[ \t\u3000]+")
_MULTI_NL = re.compile(r"\n{3,}")


def clean_text(raw: str) -> str:
    lines = []
    for line in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        s = line.rstrip()
        if _NOISE_RE.search(s):
            continue
        s = _MULTI_WS.sub(" ", s)
        lines.append(s)
    text = "\n".join(lines)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def load_documents(corpus_dir: str) -> List[Document]:
    root = Path(corpus_dir)
    if not root.exists():
        raise FileNotFoundError(f"语料目录不存在：{root}")
    docs: List[Document] = []
    for fp in sorted(list(root.glob("*.md")) + list(root.glob("*.txt"))):
        if fp.name == "sources.txt":
            continue
        raw = fp.read_text(encoding="utf-8", errors="ignore")
        title, source = fp.stem, ""
        lines = raw.split("\n")
        body_start = 0
        for i, line in enumerate(lines[:5]):
            m = re.match(r"^#\s*来源[:：]\s*(\S+)", line.strip())
            if m:
                source = m.group(1)
                body_start = max(body_start, i + 1)
            m2 = re.match(r"^#\s+(.+)$", line.strip())
            if m2 and not title:
                title = m2.group(1)
        text = clean_text("\n".join(lines[body_start:]))
        if len(text) < 100:
            continue
        docs.append(Document(doc_id=fp.stem, title=title, text=text, source=source))
    if not docs:
        raise ValueError(
            f"{root} 下没有可用语料。请先放入 8-15 篇 .md 文件（可用 scripts/fetch_corpus.py 抓取）。"
        )
    return docs


def corpus_stats(docs: List[Document]) -> dict:
    total = sum(len(d.text) for d in docs)
    return {
        "docs": len(docs),
        "total_chars": total,
        "avg_chars": round(total / len(docs), 1) if docs else 0,
        "min_chars": min((len(d.text) for d in docs), default=0),
        "max_chars": max((len(d.text) for d in docs), default=0),
    }
