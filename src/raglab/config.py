"""配置加载：读取 yaml、展开 ${ENV}、解析相对路径。"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict

import yaml

_ENV = re.compile(r"\$\{([A-Za-z0-9_]+)\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_dotenv(root: Path) -> list[str]:
    """零依赖读取项目根目录的 .env（KEY=VALUE），不覆盖已存在的环境变量。

    这样 API Key 可以只写在 .env 里，既不进代码也不进仓库（.gitignore 已排除）。
    """
    env_path = root / ".env"
    loaded: list[str] = []
    if not env_path.exists():
        return loaded
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v
            loaded.append(k)
    return loaded


def load_config(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"配置文件不存在：{p}\n请先执行：cp config/config.example.yaml config/config.yaml"
        )
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # config/ 位于项目根下，项目根 = config 文件的上两级
    root = p.resolve().parent.parent
    cfg["dotenv_keys"] = load_dotenv(root)
    cfg = _expand(cfg)
    cfg["project_root"] = str(root)
    cfg.setdefault("output_dir", "reports")
    cfg.setdefault("retrieval", {"k": 3, "rrf_k": 60})
    cfg.setdefault("eval", {"scenarios": []})
    return cfg


def resolve_path(cfg: Dict[str, Any], key: str, default: str | None = None) -> str | None:
    """把配置里的相对路径解析成绝对路径（相对项目根）。"""
    raw = cfg.get(key, default)
    if not raw:
        return None
    pp = Path(raw)
    if not pp.is_absolute():
        pp = Path(cfg["project_root"]) / pp
    return str(pp)


def api_key(cfg_section: Dict[str, Any]) -> str:
    """从配置指定的环境变量名读取密钥；未设置则返回空串。"""
    env_name = cfg_section.get("api_key_env")
    if not env_name:
        return ""
    return os.environ.get(str(env_name), "")
