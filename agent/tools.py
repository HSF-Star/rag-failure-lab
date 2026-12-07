"""Agent 工具集：三个本地可运行工具，不联网、不花钱。

对应比特鹰成长计划「RAG + Tool Calling Agent」项目要求：至少实现 2 个工具。
本实现的三个工具：
  1. search_docs  —— 文档检索（复用本项目的切块 + 向量检索）
  2. calculator   —— 四则运算（用 ast 白名单解析，不用 eval）
  3. get_date     —— 当前日期与星期

工具只做"执行"，不做"决定"。选哪个工具由 router.py 负责。
"""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Tuple


@dataclass
class ToolResult:
    tool: str
    ok: bool
    answer: str = ""          # 直接答案（calculator / get_date）
    evidence: List[Dict[str, str]] = None   # 引用来源（search_docs）
    error: str = ""

    def __post_init__(self):
        if self.evidence is None:
            self.evidence = []


# ---------- 工具 1：文档检索（RAG） ----------

def search_docs(query: str, retriever, k: int = 3) -> ToolResult:
    """在语料索引里检索，返回带 doc_id / chunk_id 的引用。"""
    try:
        cands = retriever.retrieve([query])
        if not cands:
            return ToolResult("search_docs", True, "未检索到相关内容", [])
        evidence = [
            {
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "score": round(float(s), 4),
                "text": c.return_text[:400],
            }
            for c, s in cands[:k]
        ]
        top = cands[0][0].return_text[:200]
        return ToolResult("search_docs", True, top, evidence)
    except Exception as exc:  # 工具失败要结构化返回，不中断主流程
        return ToolResult("search_docs", False, error=f"{type(exc).__name__}: {exc}")


# ---------- 工具 2：计算器 ----------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("表达式含不支持的语法")


def calculator(expr: str) -> ToolResult:
    """安全四则运算：只允许数字和白名单运算符，绝不调用 eval。"""
    expr = (expr or "").strip()
    # 从中文问句里抽出算式，如"计算 12 乘以 20 等于多少"
    expr = (expr.replace("乘以", "*").replace("乘", "*")
                 .replace("除以", "/").replace("加", "+").replace("减", "-")
                 .replace("等于多少", "").replace("是多少", "")
                 .replace("等于几", "").replace("？", "").replace("?", ""))
    import re
    m = re.search(r"[0-9\.\+\-\*/\(\)\s]+", expr)
    if not m:
        return ToolResult("calculator", False, error="没有找到可计算的算式")
    try:
        val = _eval_node(ast.parse(m.group(0).strip(), mode="eval"))
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        return ToolResult("calculator", True, str(val))
    except Exception as exc:
        return ToolResult("calculator", False, error=f"{type(exc).__name__}: {exc}")


# ---------- 工具 3：日期 ----------

def get_date(_question: str = "") -> ToolResult:
    now = datetime.now()
    weekday = "一二三四五六日"[now.weekday()]
    return ToolResult("get_date", True, f"{now.date()} 星期{weekday}")


# ---------- 工具注册表（name -> 描述 + 执行函数） ----------

@dataclass
class ToolSpec:
    name: str
    description: str       # 写清"什么时候用 / 什么时候不要用"
    run: Callable


def build_registry(retriever) -> Dict[str, ToolSpec]:
    return {
        "search_docs": ToolSpec(
            "search_docs",
            "用于回答比特鹰官网/招聘/福利/技术栈等事实性问题；不要用于纯数学计算或问今天日期。",
            lambda q: search_docs(q, retriever),
        ),
        "calculator": ToolSpec(
            "calculator",
            "用于纯四则运算；不要用于需要从文档里找答案的问题。",
            lambda q: calculator(q),
        ),
        "get_date": ToolSpec(
            "get_date",
            "用于问今天日期或星期几；不要用于文档里写的工作时间。",
            lambda q: get_date(q),
        ),
    }
