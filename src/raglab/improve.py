"""改进手段：查询改写（含 HyDE 骨架）与重排。

设计原则：LLM 不可用时自动降级为 no-op，保证整条管线永远能跑。
"""
from __future__ import annotations

import re
from typing import List, Tuple

from .chunking import Chunk
from .providers import BaseLLM
from .store import BM25

REWRITE_PROMPT = """你是搜索查询改写助手。把用户问题改写成 {n} 条适合中文向量检索的查询。
要求：
1) 保留原意，补全隐含的专业术语（例如把口语换成领域内常用说法）
2) 每条一行，不要编号，不要解释，不要引号
用户问题：{q}
"""

HYDE_PROMPT = """请写一段 80-150 字的中文说明文字，内容像是从一份公司官方文档里摘出来的一段，
用来回答下面的问题。不要分点，不要解释你在做什么，直接写正文。
问题：{q}
"""


def _clean_lines(text: str, n: int) -> List[str]:
    out: List[str] = []
    for line in (text or "").split("\n"):
        s = re.sub(r"^\s*[\-\d\.、·•]+\s*", "", line).strip().strip("\"'“”")
        if 2 <= len(s) <= 120:
            out.append(s)
        if len(out) >= n:
            break
    return out


class QueryRewriter:
    def __init__(self, llm: BaseLLM, n: int = 3):
        self.llm = llm
        self.n = n

    @property
    def enabled(self) -> bool:
        return getattr(self.llm, "available", False)

    def rewrite(self, question: str) -> List[str]:
        if not self.enabled:
            return [question]
        try:
            text = self.llm.generate(REWRITE_PROMPT.format(n=self.n, q=question))
        except Exception:
            return [question]
        extra = _clean_lines(text, self.n)
        return [question] + extra if extra else [question]


class HyDERewriter:
    """骨架：先生成"假设答案"，再用它去检索。默认不启用，供扩展对比。"""

    def __init__(self, llm: BaseLLM):
        self.llm = llm

    @property
    def enabled(self) -> bool:
        return getattr(self.llm, "available", False)

    def rewrite(self, question: str) -> List[str]:
        if not self.enabled:
            return [question]
        try:
            hyp = self.llm.generate(HYDE_PROMPT.format(q=question))
        except Exception:
            return [question]
        hyp = (hyp or "").strip()
        return [question, hyp] if len(hyp) >= 10 else [question]


class HeuristicReranker:
    """无需额外模型的轻量重排：查询词覆盖度 + 向量分数加权。"""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha

    def rerank(self, question: str, cands: List[Tuple[Chunk, float]], keep: int = 3):
        if not cands:
            return []
        q_terms = set(BM25.tokenize(question))
        max_s = max((s for _, s in cands), default=1.0) or 1.0
        scored = []
        for chunk, s in cands:
            toks = set(BM25.tokenize(chunk.return_text))
            cover = len(q_terms & toks) / max(1, len(q_terms))
            norm_s = s / max_s if max_s > 0 else 0.0
            scored.append((self.alpha * cover + (1 - self.alpha) * norm_s, chunk, s))
        scored.sort(key=lambda x: -x[0])
        # 统一返回 (chunk, score)，与 Retriever 的契约一致
        return [(c, s) for _, c, s in scored[:keep]]


class LLMReranker:
    """骨架：让 LLM 给每个候选打 0-3 相关性分。成本较高，默认不启用。"""

    PROMPT = """判断下面这段资料能否回答用户问题，只输出一个数字：
3=直接包含答案，2=包含关键线索，1=主题相关但不能回答，0=无关。
问题：{q}
资料：{d}
只输出数字。"""

    def __init__(self, llm: BaseLLM):
        self.llm = llm

    @property
    def enabled(self) -> bool:
        return getattr(self.llm, "available", False)

    def rerank(self, question: str, cands: List[Tuple[Chunk, float]], keep: int = 3):
        if not self.enabled or not cands:
            return cands[:keep]
        scored = []
        for chunk, s in cands:
            try:
                out = self.llm.generate(self.PROMPT.format(q=question, d=chunk.return_text[:600]))
                m = re.search(r"[0-3]", out or "")
                score = int(m.group(0)) if m else 0
            except Exception:
                score = 0
            scored.append((score, s, chunk))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return [(c, s) for _, s, c in scored[:keep]]
