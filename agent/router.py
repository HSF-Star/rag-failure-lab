"""工具路由器：决定一个问题该调哪个工具（或不调）。

这是离线可复现的规则式路由，不消耗 LLM token。
它刻意把"决定"和"执行"分开：router 只输出工具名 + 判断理由，
tools.py 才真正执行。这样评估时能单独统计"工具选择准确率"。

对应官方面试题第 23、33、46 题：
- 工具太多时先分类再选（这里是三类）
- Router 低置信度应转人工（这里落到 none，报告里计入失败 case）
- 显式 reasoning 能降低参数错误率（这里每步都输出 reason）
"""
from __future__ import annotations

import re
from typing import Tuple


# 文档类关键词：命中就走检索，优先级高于日期词（避免"今天的工作时间"被误判成问日期）
_DOC_KEYWORDS = [
    "比特鹰", "招聘", "岗位", "职位", "薪资", "工资", "月薪", "福利", "学历",
    "工作时间", "午休", "上班", "下班", "住房", "补贴", "成立", "办公",
    "技术栈", "Python", "RAG", "Agent", "Docker", "Redis", "FastAPI",
    "PostgreSQL", "消息队列", "实习", "面试", "导师", "期权", "社保",
    "公积金", "假期", "团队", "公司", "岗位名", "经验不限", "学历不限",
    "AI 应用", "AI应用", "后端", "前端", "爬虫", "测试", "数据开发",
    "原则", "想清楚", "福利", "面试官", "投简历", "邮箱",
]

_DATE_KEYWORDS = ["今天", "几号", "星期几", "周几", "日期", "现在几点"]

_CALC_PATTERN = re.compile(r"[0-9]")


def route(question: str) -> Tuple[str, str]:
    """返回 (tool_name, reasoning 摘要)。tool_name ∈ search_docs/calculator/get_date/none。"""
    q = (question or "").strip()

    # 1) 算式优先：同时含数字和运算意图
    calc_hint = any(k in q for k in ["计算", "算一下", "乘以", "除以", "加", "减",
                                    "等于多少", "是多少", "等于几"])
    if calc_hint and _CALC_PATTERN.search(q) and not any(k in q for k in ["薪资", "工资", "月薪", "K"]):
        return "calculator", "含数字且出现运算意图词，判为纯计算；不是文档事实题"

    # 2) 文档事实题优先于日期题
    hit_doc = [k for k in _DOC_KEYWORDS if k in q]
    if hit_doc:
        return "search_docs", f"命中文档关键词 {hit_doc[:3]}，需从语料里查证，不能凭记忆回答"

    # 3) 日期题
    hit_date = [k for k in _DATE_KEYWORDS if k in q]
    if hit_date:
        return "get_date", f"命中日期关键词 {hit_date[:2]}，属于运行时信息，不查文档"

    # 4) 低置信度：不调用工具，交人工/直接回答
    return "none", "未命中任何工具触发条件，按低置信度处理，不猜、不编"


if __name__ == "__main__":
    for s in ["比特鹰月薪多少？", "12 乘以 20 等于多少", "今天星期几",
              "今天的工作时间是几点到几点？", "随便聊两句"]:
        tool, why = route(s)
        print(f"{s}  ->  {tool}  |  {why}")
