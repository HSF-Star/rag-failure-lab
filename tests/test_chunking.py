"""切块与检索的单元测试：python -m unittest discover -s tests"""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from raglab.chunking import (  # noqa: E402
    boundary_cuts,
    fixed_chars,
    parent_child,
    sentence_boundary,
    split_sentences,
)
from raglab.evaluate import contains, evidence_ranks, norm  # noqa: E402
from raglab.store import BM25  # noqa: E402

TEXT = (
    "比特鹰是一家 AI 产品型公司。"
    "我们不卡学历、不卡专业，看学习能力与工程落地能力。"
    "AI 应用开发工程师负责线上 AI 对话与 Agent 系统的开发、调优与维护。"
    "需要熟悉 Python，能熟练编写 asyncio 异步代码。"
    "模型输出不稳定，怎么约束和验证，是评估体系要解决的问题。"
    "我们希望你理解 RAG 与向量检索原理，知道朴素的切块与检索为什么会失效。"
) * 3


class TestChunking(unittest.TestCase):
    def test_split_sentences_keeps_punct(self):
        sents = split_sentences("第一句。第二句！第三句？")
        self.assertEqual(len(sents), 3)
        self.assertTrue(sents[0].endswith("。"))

    def test_fixed_covers_all_text(self):
        chunks = fixed_chars("d1", TEXT, size=100, overlap=0)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].start, 0)
        self.assertEqual(chunks[-1].end, len(TEXT))
        for c in chunks:
            self.assertLessEqual(len(c.text), 100)

    def test_fixed_with_overlap(self):
        chunks = fixed_chars("d1", TEXT, size=100, overlap=20)
        self.assertEqual(chunks[1].start, 80)

    def test_sentence_ends_at_boundary(self):
        chunks = sentence_boundary("d1", TEXT, target_size=100)
        for c in chunks[:-1]:
            self.assertIn(c.text[-1], "。！？!?；;\n")

    def test_parent_child_context(self):
        children = parent_child("d1", TEXT, parent_size=200, child_size=50)
        self.assertGreater(len(children), 0)
        for c in children:
            self.assertIsNotNone(c.parent_id)
            self.assertGreater(len(c.return_text), len(c.text))

    def test_boundary_cuts_detected(self):
        chunks = fixed_chars("d1", TEXT, size=60, overlap=0)
        cuts = boundary_cuts(chunks, TEXT)
        self.assertGreater(len(cuts), 0)


class TestEvaluate(unittest.TestCase):
    def test_norm_and_contains(self):
        self.assertTrue(contains("模型输出不稳定，怎么约束和验证", "模型输出不稳定，怎么约束和验证"))
        self.assertTrue(contains("模型输出 不稳定 怎么约束", "模型输出不稳定"))
        self.assertFalse(contains("完全无关的内容", "模型输出不稳定"))

    def test_evidence_ranks(self):
        chunks = fixed_chars("d1", TEXT, size=200, overlap=0)
        ev = [{"doc": "d1", "quote": "我们不卡学历、不卡专业"}]
        ranks = evidence_ranks(chunks, ev)
        self.assertGreaterEqual(ranks[0], 1)

    def test_multihop_coverage(self):
        chunks = fixed_chars("d1", TEXT, size=200, overlap=0)
        ev = [
            {"doc": "d1", "quote": "我们不卡学历、不卡专业"},
            {"doc": "d1", "quote": "知道朴素的切块与检索为什么会失效"},
        ]
        ranks = evidence_ranks(chunks, ev)
        self.assertEqual(len(ranks), 2)


class TestBM25(unittest.TestCase):
    def test_rank_prefers_matching_doc(self):
        chunks = fixed_chars("d1", TEXT, size=200, overlap=0)
        bm = BM25(chunks)
        res = bm.search("asyncio 异步代码", k=3)
        self.assertTrue(res)
        self.assertTrue(any("asyncio" in c.return_text for c, _ in res))


if __name__ == "__main__":
    unittest.main()
