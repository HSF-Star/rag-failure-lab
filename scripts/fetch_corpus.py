"""抓取公开页面语料（礼貌模式：限页数、限速、只存正文）。

用法：
  python scripts/fetch_corpus.py --sources data/raw/sources.txt --out data/raw

注意：
1. 只抓公开可访问页面，页数默认上限 15，请求间隔 1.2 秒
2. 不要用于抓取需要登录的招聘平台
3. 抓下来的正文请勿提交到公开仓库（.gitignore 已排除）
"""
from __future__ import annotations

import argparse
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

import requests

UA = "Mozilla/5.0 (compatible; rag-failure-lab/0.1; research use)"
SKIP_TAGS = {"script", "style", "noscript", "svg", "head", "nav", "footer"}
BLOCK_TAGS = {"p", "br", "div", "li", "h1", "h2", "h3", "h4", "h5", "tr", "section", "article"}


class TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip_depth += 1
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1

    def handle_data(self, data):
        if self.skip_depth:
            return
        t = data.strip()
        if t:
            self.parts.append(t)

    def text(self) -> str:
        raw = "".join(self.parts) if self.parts else ""
        raw = re.sub(r"[ \t\u3000]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def slug_from_url(url: str) -> str:
    p = urlparse(url)
    tail = (p.path.strip("/") or "index").replace("/", "_")
    host = p.netloc.replace(".", "_")
    slug = f"{host}_{tail}"
    slug = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff]", "_", slug)
    return slug[:80] or "page"


def fetch(url: str, timeout: int = 20) -> str:
    resp = requests.get(url, headers={"User-Agent": UA}, timeout=timeout)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    ex = TextExtractor()
    ex.feed(resp.text)
    return ex.text()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="data/raw/sources.txt")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--max-pages", type=int, default=15)
    ap.add_argument("--sleep", type=float, default=1.2)
    args = ap.parse_args()

    src = Path(args.sources)
    if not src.exists():
        print(f"[error] 找不到 {src}")
        return 1
    urls = [
        line.strip()
        for line in src.read_text(encoding="utf-8").split("\n")
        if line.strip() and not line.strip().startswith("#")
    ][: args.max_pages]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    for i, url in enumerate(urls, 1):
        name = slug_from_url(url) + ".md"
        path = out_dir / name
        try:
            text = fetch(url)
            if len(text) < 200:
                print(f"[skip] {url} 正文过短（{len(text)} 字），可能需登录或为 JS 渲染")
                continue
            header = f"# 来源: {url}\n抓取时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            path.write_text(header + text, encoding="utf-8")
            print(f"[{i}/{len(urls)}] {name}  ({len(text)} 字)")
            ok += 1
        except Exception as e:
            print(f"[fail] {url} -> {e}")
        time.sleep(args.sleep)

    print(f"\n完成：{ok}/{len(urls)} 篇写入 {out_dir}")
    print("提醒：公众号文章通常有反爬，建议手动复制粘贴保存为 data/raw/xxx.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
