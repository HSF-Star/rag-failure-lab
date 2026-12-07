# 朴素 RAG 失效实验（rag-failure-lab）

一个最小、可复现、可扩展的对照实验，回答一个问题：

> **朴素 RAG（固定长度切块 + 纯向量检索）在中文文档上会以哪几种固定方式失效？每种失效由哪个环节导致？改进后能救回多少？**

对应比特鹰 JD 第四条要求：「知道朴素的『切块—Embedding—检索』为什么会失效，并能提出改进方向」。

设计说明书：工作区文档 `朴素RAG失效实验_设计与实施手册.md`。

---

## 一、当前状态（2026-12-07）

| 项 | 状态 |
|---|---|
| 语料 | 9 篇 / 约 3.5 万汉字（比特鹰官网 8 页 + 阿里云 embedding 文档 1 篇） |
| 题集 | 27 题：S0×8、S1×7、S2×8、S3×4，**全部通过逐字引文校验** |
| 对照组 | 最小版 3 组（naive / boundary / hybrid），已用真实 `text-embedding-v4` 跑出正式数字，见 `RESULTS.md` |
| 真实结果 | naive 44.44% / boundary 59.26% / hybrid 51.85%；S1 腰斩题 0/7 → 6/7 → 0/7 |
| Agent 层 | `agent/` 子目录：RAG + Tool Calling Agent（3 工具 + 20 题评估集 + 失败分析），见 `agent/README.md` |
| 在线仓库 | `https://github.com/HSF-Star/rag-failure-lab`（公开，正文与密钥不入库） |

---

## 二、跑起来（4 步）

```bash
cd rag-failure-lab
pip install -r requirements.txt

# 1. 写 key（只写这一行，.env 不会进仓库）
cp .env.example .env
#    编辑 .env：DASHSCOPE_API_KEY=sk-xxx

# 2. 自检：确认 key、端点、模型维度真的可用（不通过就别往下跑）
python run.py check --config config/config.yaml

# 3. 看语料与切块，确认腰斩位置合理
python run.py build --config config/config.yaml

# 4. 跑实验 + 出报告
python run.py run    --config config/config.yaml
python run.py report --results reports/results.csv --out reports/report.md
```

`run` 默认用配置里的真实 embedding。先用 hash 验证代码是通的：

```bash
python run.py run --config config/config.yaml --embedder hash
```

> hash 是字符 bigram 哈希向量，**没有语义能力**，只用来确认管线不报错。
> 报告会自动在 Embedding 一栏标注「⚠️ 调试用·无语义」，并提示这组数字不能对外使用。

---

## 三、命令速查

| 命令 | 作用 |
|---|---|
| `python run.py check --config ...` | 自检 key / 端点 / 模型 / 维度，打印实测耗时与相似度 |
| `python run.py build --config ...` | 语料统计 + 三种切块块数 + 定长切块的腰斩位置 |
| `python run.py run --config ...` | 跑「变体 × query」，写 `reports/results.csv` |
| `python run.py report --results ... --out ...` | 生成 markdown 报告（含健康检查与消融表） |
| `python scripts/verify_queries.py --config ...` | **质量闸门**：校验每条 gold 引文是否逐字存在于语料 |
| `python scripts/make_queries.py --config ...` | 从真实腰斩点批量生成 S1 候选题骨架 |
| `python scripts/fetch_corpus.py --sources ...` | 按 `sources.txt` 礼貌抓取公开页面（限页数、限速） |
| `python tests/test_chunking.py` | 切块单元测试，预期 10 项全 OK |

---

## 四、目录

```
rag-failure-lab/
├── config/
│   ├── config.example.yaml     # 模板（最小版 3 组，已填百炼默认值）
│   ├── config.yaml             # 工作副本（.gitignore 排除）
│   └── config.full.yaml        # 完整版 5 组消融（含 LLM 改写）
├── data/
│   ├── raw/                    # 语料（.gitignore 排除正文，勿公开）
│   │   └── sources.txt         # 来源 URL 清单（唯一会入库的文件）
│   └── queries/
│       ├── queries.yaml        # 正式题集 27 题
│       └── queries.example.yaml# 格式示例
├── src/raglab/
│   ├── config.py               # 配置加载 + .env 读取 + 路径解析
│   ├── corpus.py               # 语料加载、噪声清洗
│   ├── chunking.py             # 三种切块 + boundary_cuts（定位腰斩）
│   ├── providers.py            # Embedder（api/local/hash）+ LLM
│   ├── store.py                # 向量库 + 中文 bigram BM25
│   ├── retrieve.py             # 检索器 + RRF 融合
│   ├── improve.py              # 查询改写 / HyDE 骨架 / 重排
│   ├── evaluate.py             # Recall@k / MRR / 全覆盖率
│   ├── pipeline.py             # 编排：变体 × query
│   ├── report.py               # 生成报告（含 S0 健康检查）
│   └── cli.py                  # 命令行入口（build/check/run/report）
├── scripts/
│   ├── fetch_corpus.py         # 礼貌抓取
│   ├── make_queries.py         # 腰斩点 → S1 候选题骨架
│   └── verify_queries.py       # 引文逐字校验
├── agent/                      # 项目 2：RAG + Tool Calling Agent
│   ├── tools.py                # 3 个工具（search_docs / calculator / get_date）
│   ├── router.py               # 规则式路由（工具名 + 判断理由）
│   ├── evalset.yaml            # 20 题评估集
│   ├── run_agent.py            # 一键评估，出 reports/agent/
│   └── README.md               # 结果数字与验收对照
├── tests/test_chunking.py
└── reports/                    # 输出
```

---

## 五、变体设计（严格单变量）

最小版（`config.yaml`）只变一个因素，便于归因：

| 变体 | 切块 | 查询 | 检索 | 检验什么 |
|---|---|---|---|---|
| `naive` | fixed 512 | 原样 | 向量 k=3 | 基线 |
| `boundary` | 按句边界 | 原样 | 向量 k=3 | **H1：切块腰斩** |
| `hybrid` | fixed 512 | 原样 | 向量 + BM25 k=3 | **H2：词汇鸿沟** |

完整版（`config.full.yaml`）再加两组：

| 变体 | 切块 | 查询 | 检索 | 重排 |
|---|---|---|---|---|
| `rewrite` | fixed 512 | LLM 改写 ×3 | 向量 k=3 | 无 |
| `full` | parent-child | LLM 改写 | 向量+BM25 k=6 | heuristic → top3 |

---

## 六、加题的正确顺序（别跳过第 2 步）

```bash
# 1. 从真实腰斩点导出候选（quote 已填好，question 是 TODO）
python scripts/make_queries.py --config config/config.yaml --out data/queries/s1_candidates.yaml

# 2. 手写 question：用「用户会怎么问」，不要照抄原文用词
#    照抄原文 = 词面重合 = 假命中，测不出任何东西

# 3. 粘回 queries.yaml，然后过闸门
python scripts/verify_queries.py --config config/config.yaml
```

`verify_queries.py` 会检查：引文是否逐字存在、S3 是否≥2 条 evidence、id 是否重复、scenario 是否合法。
**它不通过就不要跑 `run`**——否则得到的 Recall@k 是假的。

---

## 七、常见报错

| 现象 | 原因 | 处理 |
|---|---|---|
| `[未通过] 环境变量 DASHSCOPE_API_KEY 为空` | 没建 `.env` 或变量名写错 | 按提示建 `.env` |
| `Embedding 接口失败 404` | 端点已迁移（新网关按业务空间分域名） | 把 `endpoint` 换成 `https://<业务空间ID>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/embeddings`，或用 `fallback_endpoint` |
| `Embedding 接口失败 401/403` | Key 与地域不匹配，或未开通模型 | 核对百炼控制台的 Key 与模型权限 |
| 报告里 S0 不满分 | 语料/标注/切块/向量任一处有问题 | 看报告 3.1 健康检查的四步排查顺序 |
| `两句相似度接近 1` | 接口返回固定向量 | 换模型或检查 `dimensions` 参数 |

---

## 八、合规

- `data/raw/` 与 `.env` 均在 `.gitignore` 中：**正文与密钥都不入库**
- 公开仓库只提交 `sources.txt`（URL）与抓取脚本，别人可自行复现语料
- 报告与截图只引用短片段（<100 字）并标注来源
- 不抓取需要登录的招聘平台数据；抓取限页数、限速（默认 1 秒/页）
