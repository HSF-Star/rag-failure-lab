"""命令行入口。

用法：
  python -m raglab.cli build  --config config/config.yaml
  python -m raglab.cli run    --config config/config.yaml [--embedder hash]
  python -m raglab.cli report --results reports/results.csv --out reports/report.md
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from .chunking import boundary_cuts, build_chunks
from .config import api_key, load_config, resolve_path
from .corpus import corpus_stats, load_documents
from .pipeline import build_indices, run
from .providers import make_embedder
from .report import build_report


def cmd_build(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    docs = load_documents(resolve_path(cfg, "corpus_dir", "data/raw"))
    stats = corpus_stats(docs)
    print("== 语料统计 ==")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    ch_cfg = cfg.get("chunking", {})
    print("\n== 各切块策略 ==")
    for method in ("fixed", "sentence", "parent_child"):
        chunks = []
        for d in docs:
            chunks.extend(build_chunks(d.doc_id, d.text, method, ch_cfg.get(method, {})))
        avg = sum(len(c.text) for c in chunks) / max(1, len(chunks))
        print(f"  {method}: {len(chunks)} 块, 平均 {avg:.1f} 字")
        if method == "fixed":
            cuts = []
            for d in docs:
                dc = build_chunks(d.doc_id, d.text, method, ch_cfg.get(method, {}))
                cuts.extend(boundary_cuts(dc, d.text))
            print(f"    -> 块尾非句子结尾的位置共 {len(cuts)} 处（S1 场景从这里出题）")
            for c in cuts[:5]:
                print(f"       尾部「…{c['tail']}」| 下一块开头「{c['next_head']}…」")


def cmd_check(args: argparse.Namespace) -> None:
    """自检：确认 API Key、端点、模型、维度是否真的可用。"""
    cfg = load_config(args.config)
    emb_cfg = cfg.get("embedder", {})
    env_name = emb_cfg.get("api_key_env", "")
    key = api_key(emb_cfg)

    print("== 配置自检 ==")
    print(f"  配置文件    : {args.config}")
    print(f"  语料目录    : {resolve_path(cfg, 'corpus_dir', 'data/raw')}")
    if cfg.get("dotenv_keys"):
        print(f"  已从 .env 读取: {', '.join(cfg['dotenv_keys'])}")
    print(f"  embedder    : provider={emb_cfg.get('provider')} model={emb_cfg.get('model')}")
    print(f"  端点        : {emb_cfg.get('endpoint')}")
    if emb_cfg.get("fallback_endpoint"):
        print(f"  回退端点    : {emb_cfg.get('fallback_endpoint')}")
    print(f"  维度设置    : {emb_cfg.get('dimensions') or '(模型默认)'}")

    if not key:
        print(f"\n[未通过] 环境变量 {env_name} 为空。")
        print(f"  做法一：在项目根目录新建 .env，写入一行  {env_name}=你的key")
        print(f"  做法二：export {env_name}=你的key")
        print("  暂时没有 key 也可以先跑：python run.py run --config config/config.yaml --embedder hash")
        return

    masked = key[:4] + "*" * max(0, len(key) - 8) + key[-4:] if len(key) > 8 else "****"
    print(f"  API Key     : {masked}")

    try:
        emb = make_embedder(emb_cfg, "api")
        t0 = time.time()
        vecs = emb.encode(["上午的工作时间是几点到几点", "向量维度与批次上限的说明"])
        cost = time.time() - t0
    except Exception as e:  # noqa: BLE001 - 自检需要把原始错误原样给用户
        print(f"\n[未通过] 调用失败：{e}")
        print("  常见原因：端点已迁移 / Key 属于其他地域 / 模型名不在该账号可用列表")
        return

    dim = vecs.shape[1]
    sim = float(np.dot(vecs[0], vecs[1]))
    print("\n== 实测结果 ==")
    print(f"  返回向量    : {vecs.shape[0]} 条 × {dim} 维，耗时 {cost:.2f}s")
    print(f"  两句相似度  : {sim:.3f}（余弦，已归一化）")
    expected = emb_cfg.get("dimensions")
    if expected and int(expected) != dim:
        print(f"  [警告] 配置 dimensions={expected}，实际返回 {dim} 维，请改配置")
    if sim > 0.98:
        print("  [警告] 两句无关文本相似度接近 1，向量可能未生效（检查是否返回了全零/固定向量）")
    print("\n[通过] 可以跑正式实验：python run.py build --config " + args.config)


def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    csv_path = run(cfg, embedder_override=args.embedder)
    print(f"\n下一步：python -m raglab.cli report --results {csv_path} --out reports/report.md")


def cmd_report(args: argparse.Namespace) -> None:
    build_report(args.results, args.out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="raglab", description="朴素 RAG 失效实验")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="检查语料与切块统计，列出切块腰斩位置")
    b.add_argument("--config", default="config/config.yaml")
    b.set_defaults(func=cmd_build)

    c = sub.add_parser("check", help="自检 API Key / 端点 / 模型维度是否可用")
    c.add_argument("--config", default="config/config.yaml")
    c.set_defaults(func=cmd_check)

    r = sub.add_parser("run", help="跑所有对照组，输出 results.csv")
    r.add_argument("--config", default="config/config.yaml")
    r.add_argument("--embedder", choices=["api", "local", "hash"], default=None,
                   help="覆盖配置里的 embedding 后端；hash 仅用于跑通管线")
    r.set_defaults(func=cmd_run)

    rp = sub.add_parser("report", help="从 results.csv 生成 markdown 报告")
    rp.add_argument("--results", default="reports/results.csv")
    rp.add_argument("--out", default="reports/report.md")
    rp.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    try:
        args.func(args)
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
