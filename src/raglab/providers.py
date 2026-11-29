"""Embedding 与 LLM 的抽象与实现。

三种 embedding 后端：
- api   : 任何 OpenAI 兼容的 /embeddings 接口（推荐，中文效果好）
- local : sentence-transformers 本地模型
- hash  : 字符 bigram 哈希向量，零依赖、可跑通管线，但【没有语义能力】，仅用于调试
"""
from __future__ import annotations

import re
import zlib
from typing import Any, Dict, List

import numpy as np
import requests

from .config import api_key


class BaseEmbedder:
    name: str = "base"
    dim: int = 0

    def encode(self, texts: List[str]) -> np.ndarray:
        raise NotImplementedError


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class APIEmbedder(BaseEmbedder):
    def __init__(self, cfg: Dict[str, Any]):
        self.endpoint = cfg.get("endpoint", "")
        if not self.endpoint:
            raise ValueError("embedder.endpoint 未配置")
        self.fallback_endpoint = cfg.get("fallback_endpoint", "") or ""
        self.model = cfg.get("model", "")
        self.dimensions = int(cfg.get("dimensions") or 0)
        self.key = api_key(cfg)
        if not self.key:
            raise ValueError(
                f"未读到 API Key。请设置环境变量 {cfg.get('api_key_env')}，"
                f"或改用 --embedder hash 先跑通管线"
            )
        self.batch_size = int(cfg.get("batch_size", 16))
        self.timeout = int(cfg.get("timeout", 30))
        self.name = f"api:{self.model}"
        self.active_endpoint = self.endpoint

    def _payload(self, batch: List[str]) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": self.model, "input": batch}
        if self.dimensions:
            body["dimensions"] = self.dimensions
        return body

    def _post(self, endpoint: str, batch: List[str]):
        return requests.post(
            endpoint,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            json=self._payload(batch),
            timeout=self.timeout,
        )

    def encode(self, texts: List[str]) -> np.ndarray:
        vecs: List[List[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = self._post(self.active_endpoint, batch)
            # 端点迁移/写错时会返回 404 或 400；若配置了可用回退地址则自动切换一次
            if resp.status_code in (400, 404) and self.fallback_endpoint:
                if "{" not in self.fallback_endpoint:
                    alt = self._post(self.fallback_endpoint, batch)
                    if alt.status_code == 200:
                        self.active_endpoint = self.fallback_endpoint
                        resp = alt
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Embedding 接口失败 {resp.status_code}: {resp.text[:300]}\n"
                    f"  当前端点：{self.active_endpoint}\n"
                    f"  排查：python run.py check --config <你的配置>"
                )
            data = resp.json()
            items = data.get("data", [])
            items = sorted(items, key=lambda x: x.get("index", 0))
            if len(items) != len(batch):
                raise RuntimeError(f"返回条数不匹配：{len(items)} vs {len(batch)}")
            vecs.extend([it["embedding"] for it in items])
        m = np.array(vecs, dtype=np.float32)
        self.dim = m.shape[1]
        return _normalize(m)


class LocalEmbedder(BaseEmbedder):
    def __init__(self, cfg: Dict[str, Any]):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError("使用 local 后端需先安装：pip install sentence-transformers") from e
        self.model_name = cfg.get("local_model", "BAAI/bge-small-zh-v1.5")
        self.model = SentenceTransformer(self.model_name)
        self.name = f"local:{self.model_name}"

    def encode(self, texts: List[str]) -> np.ndarray:
        m = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        self.dim = m.shape[1]
        return _normalize(np.asarray(m, dtype=np.float32))


class HashEmbedder(BaseEmbedder):
    """字符 bigram 哈希向量。确定性、零依赖，但没有任何语义能力。"""

    def __init__(self, cfg: Dict[str, Any] | None = None, dim: int = 2048):
        self.dim = dim
        self.name = "hash:bigram"

    @staticmethod
    def _vec(text: str, dim: int) -> np.ndarray:
        v = np.zeros(dim, dtype=np.float32)
        s = re.sub(r"\s+", "", text or "")
        if not s:
            return v
        for i in range(max(1, len(s) - 1)):
            gram = s[i : i + 2] if len(s) > 1 else s
            v[zlib.crc32(gram.encode("utf-8")) % dim] += 1.0
        return v

    def encode(self, texts: List[str]) -> np.ndarray:
        m = np.stack([self._vec(t, self.dim) for t in texts])
        return _normalize(m)


def make_embedder(cfg: Dict[str, Any], override: str | None = None) -> BaseEmbedder:
    provider = (override or cfg.get("provider", "api")).lower()
    if provider == "api":
        return APIEmbedder(cfg)
    if provider == "local":
        return LocalEmbedder(cfg)
    if provider == "hash":
        return HashEmbedder(cfg)
    raise ValueError(f"未知 embedder.provider：{provider}")


# ----------------------------- LLM -----------------------------

class BaseLLM:
    name = "null"
    available = False

    def generate(self, prompt: str, system: str | None = None) -> str:
        return ""


class NullLLM(BaseLLM):
    pass


class APIChatLLM(BaseLLM):
    def __init__(self, cfg: Dict[str, Any]):
        self.endpoint = cfg.get("endpoint", "")
        self.model = cfg.get("model", "")
        self.key = api_key(cfg)
        self.temperature = float(cfg.get("temperature", 0.0))
        self.max_tokens = int(cfg.get("max_tokens", 256))
        self.timeout = int(cfg.get("timeout", 30))
        self.name = f"llm:{self.model}"
        self.available = bool(self.endpoint and self.model and self.key)

    def generate(self, prompt: str, system: str | None = None) -> str:
        if not self.available:
            return ""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = requests.post(
            self.endpoint,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"LLM 接口失败 {resp.status_code}: {resp.text[:300]}")
        return resp.json()["choices"][0]["message"]["content"]


def make_llm(cfg: Dict[str, Any]) -> BaseLLM:
    provider = (cfg or {}).get("provider", "null")
    if provider == "api":
        return APIChatLLM(cfg)
    return NullLLM()
