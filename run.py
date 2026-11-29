"""免安装启动器：python run.py <子命令>

作用是把 src/ 加入 sys.path，这样不用 pip install -e . 也能跑。
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from raglab.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
