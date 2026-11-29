"""切块策略：fixed / sentence / parent_child。

设计要点：
- Chunk.context 是「命中后返回给 LLM 的文本」。父子文档里命中子块、返回父块，
  这是提升召回相关性与上下文完整性的常见做法。
- 每种策略都保留 start/end 偏移，便于定位"切块腰斩"的具体位置（S1 场景依赖它）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

# 中文分句：在 。！？；以及换行后切开，保留标点
_SENT_END = re.compile(r"(?<=[。！？!?；;\n])")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    start: int = 0
    end: int = 0
    parent_id: str | None = None
    context: str = ""          # 返回给 LLM 的文本（默认空=用 text）
    meta: Dict = field(default_factory=dict)

    @property
    def return_text(self) -> str:
        return self.context or self.text

    def __len__(self) -> int:
        return len(self.text)


def split_sentences(text: str) -> List[str]:
    parts = [p for p in _SENT_END.split(text) if p.strip()]
    return parts or ([text] if text.strip() else [])


def fixed_chars(doc_id: str, text: str, size: int = 512, overlap: int = 0) -> List[Chunk]:
    """固定长度切块（朴素基线）。overlap 必须小于 size。"""
    if size <= 0:
        raise ValueError("size 必须为正整数")
    overlap = max(0, min(overlap, size - 1))
    step = size - overlap
    out: List[Chunk] = []
    i, idx = 0, 0
    while i < len(text):
        seg = text[i : i + size]
        if seg.strip():
            out.append(
                Chunk(
                    chunk_id=f"{doc_id}#c{idx}",
                    doc_id=doc_id,
                    text=seg,
                    start=i,
                    end=i + len(seg),
                )
            )
            idx += 1
        i += step
    return out


def sentence_boundary(doc_id: str, text: str, target_size: int = 512) -> List[Chunk]:
    """按句子边界切块：句子不跨块，块长尽量接近 target_size。"""
    sents = split_sentences(text)
    out: List[Chunk] = []
    buf: List[str] = []
    buf_len = 0
    cur_start = 0
    idx = 0

    def flush() -> None:
        nonlocal buf, buf_len, cur_start, idx
        if not buf:
            return
        seg = "".join(buf)
        out.append(
            Chunk(
                chunk_id=f"{doc_id}#s{idx}",
                doc_id=doc_id,
                text=seg,
                start=cur_start,
                end=cur_start + len(seg),
            )
        )
        idx += 1
        cur_start += len(seg)
        buf, buf_len = [], 0

    for s in sents:
        if buf and buf_len + len(s) > target_size:
            flush()
        buf.append(s)
        buf_len += len(s)
    flush()
    return out


def parent_child(
    doc_id: str,
    text: str,
    parent_size: int = 512,
    child_size: int = 128,
) -> List[Chunk]:
    """父子文档：用小块（child）检索，命中后返回大块（parent）作为上下文。"""
    if child_size >= parent_size:
        raise ValueError("child_size 必须小于 parent_size")
    children: List[Chunk] = []
    for pi, parent in enumerate(fixed_chars(doc_id, text, size=parent_size, overlap=0)):
        pid = f"{doc_id}#p{pi}"
        parent.chunk_id = pid
        parent.context = parent.text
        for ci, child in enumerate(
            fixed_chars(f"{doc_id}_p{pi}", parent.text, size=child_size, overlap=0)
        ):
            # 关键：子块的 doc_id 必须保持原文档 id，否则按文档过滤 gold 时会全部失配
            child.doc_id = doc_id
            child.chunk_id = f"{pid}#c{ci}"
            child.parent_id = pid
            child.context = parent.text
            children.append(child)
    return children


CHUNKERS = {
    "fixed": fixed_chars,
    "sentence": sentence_boundary,
    "parent_child": parent_child,
}


def build_chunks(doc_id: str, text: str, method: str, params: Dict) -> List[Chunk]:
    if method == "fixed":
        return fixed_chars(doc_id, text, size=int(params.get("size", 512)),
                           overlap=int(params.get("overlap", 0)))
    if method == "sentence":
        return sentence_boundary(doc_id, text, target_size=int(params.get("target_size", 512)))
    if method == "parent_child":
        return parent_child(doc_id, text,
                            parent_size=int(params.get("parent_size", 512)),
                            child_size=int(params.get("child_size", 128)))
    raise ValueError(f"未知切块方法：{method}，可选 {list(CHUNKERS)}")


def boundary_cuts(chunks: List[Chunk], text: str) -> List[dict]:
    """找出"块尾不是句子结尾"的位置，用于构造 S1 场景。"""
    cuts = []
    for c in chunks:
        tail = c.text[-12:]
        if tail and tail[-1] not in "。！？!?；;\n":
            cuts.append({
                "chunk_id": c.chunk_id,
                "end": c.end,
                "tail": tail,
                "next_head": text[c.end : c.end + 12],
            })
    return cuts
