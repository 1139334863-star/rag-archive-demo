# 档案 RAG 检索 Demo —— 不同切片策略对档案检索的影响

> 面向档案 / 非结构化文档治理场景的轻量化 RAG 学习项目，用于验证「切分策略」对检索召回效果的影响。

**一句话故事**：档案实习中发现人工检索存量文档低效 → 用 RAG 验证不同切片策略对档案检索的影响。

## 1. 项目定位

- **场景**：存量档案数字化后的智能检索（模拟），服务 AI 知识库运营方向。
- **性质**：个人学习 Demo，不做高并发、企业级功能。
- **核心实验**：对比「固定字符长度切分」与「语义切分」两种策略，量化其对召回的影响。

## 2. 技术栈

| 层 | 选型 |
|---|---|
| 框架 | Python 3.13 + LangChain（切分器 / 加载器 / LLM 编排） |
| 向量库 | Chroma（本地持久化） |
| 嵌入模型 | BAAI/bge-m3（开源本地，1024 维，中文效果好，零成本） |
| 生成模型 | 二选一：DeepSeek API（按量付费、低价）或 本地大模型（Ollama，免费） |

## 3. 项目结构

```
rag-archive-demo/
├── check_env.py          # 步骤1：环境自检
├── common.py             # 共享：路径配置 / 文本清洗 / 文档加载 / 嵌入模型
├── step2_make_data.py    # 步骤2：生成 12 份模拟档案 txt（含元数据）
├── step3_load_clean.py   # 步骤3：加载 + 清洗（质检）
├── step4_chunk.py        # 步骤4：两种切分方案（核心对比）
├── step5_embed.py        # 步骤5：加载 bge-m3
├── step6_store.py        # 步骤6：两套切分分别入库
├── step7_retrieve.py     # 步骤7：向量召回 + 元数据过滤
├── step8_rag.py          # 步骤8：RAG 问答
├── step9_evaluate.py     # 步骤9：召回效果评估
├── data/                 # 12 份模拟档案（人事/财务/合同/会议/工程/发文）
└── chroma_db/            # 向量库持久化目录
```

## 4. 业务流程（对应档案业务环节）

| 步骤 | 代码 | 对应档案业务 |
|---|---|---|
| 素材生成 | step2 | 著录（填写档号/分类/日期/标题） |
| 加载清洗 | step3 | 著录拆解 + 质检（去乱码/空行/统一格式） |
| 切分 | step4 | 分卷 / 目录组织 |
| 嵌入 | step5 | 向量化 |
| 入库 | step6 | 入库 / 上架 |
| 检索 | step7 | 检索调档 |
| 问答 | step8 | 咨询服务 |
| 评估 | step9 | 质量评估 |

## 5. 快速开始

```bash
# 1) 建虚拟环境并安装依赖（建议走阿里云源；详见 check_env.py 顶部说明）
python -m venv venv
venv\Scripts\activate
pip install -i https://mirrors.aliyun.com/pypi/simple/ torch sentence-transformers chromadb langchain langchain-community langchain-text-splitters langchain-huggingface langchain-experimental langchain-openai

# 2) 按顺序执行（首次会自动下载 bge-m3 约 2.3GB）
python step2_make_data.py   # 生成素材
python step3_load_clean.py  # 加载清洗
python step4_chunk.py       # 两种切分对比
python step5_embed.py       # 加载模型（可独立验证）
python step6_store.py       # 入库两套集合
python step7_retrieve.py    # 检索演示
python step9_evaluate.py    # 评估对比

# 3) 问答（需先配 LLM）
set DEEPSEEK_API_KEY=sk-xxx
python step8_rag.py
```

### 关键踩坑记录（复现必看）

1. **模型下载走国内镜像**：直连 huggingface.co 会被墙（502），脚本内已设 `HF_ENDPOINT=https://hf-mirror.com`。
2. **pip 源**：清华镜像对 pip 返回 403，改用阿里云源（`-i https://mirrors.aliyun.com/pypi/simple/`）。
3. **中文语义切分必须改切句正则**：`SemanticChunker` 默认切句正则只认英文标点 `[.?!]`，中文文本会整篇当成一句、永远切不开，须显式加 `(?<=[.?!。？！；])\s*`。
4. **语义切分阈值**：默认 95 分位太保守，中文短文本主题边界浅，改用 70 分位。

## 6. 核心结论（切分对比实验）

以「馆党委扩大会议纪要」为例（12 句、4 个主题）：

- **固定切分（31 块）**：按 80 字符机械切分，会议纪要被切成 7 块，且多处从主题中间切断、残留句首标点。
- **语义切分（23 块）**：会议纪要恰好切成 4 块，党建 / 干部 / 工程 / 安全各成完整一块。

**召回评估（top3）**：两套方案命中率均为 5/5（小语料差异不明显），但针对「整改意见」这类**具体主题**提问时，语义切分命中目标排第 1，固定切分排第 2。

**端到端问答对比（接入 DeepSeek，同问题、同模型、同 k=3）**——这是最有说服力的一组结果：

| 问句 | 固定切分 | 语义切分 |
|---|---|---|
| 「验收提出了哪些整改意见？」 | ❌ 整改意见段落掉出 top3 → 模型只能答「无法确认」 | ✅ 第 3 位召回整改意见段 → 正确答出「消防通道清理、应急照明灯更换、一个月内整改、报监理复查」，并标注档号 |

> 同样的问题、同样的模型、同样的召回条数，**仅仅切分策略不同，答案就从"答不出"变成"答得准"**。这直观证明了：语义切分把"整改意见"作为一个完整主题块保留下来，检索时整块能更精准地顶上具体问题。

## 7. 局限与改进方向

- 语料仅 12 份短文，结论在小规模下有效；换真实长档案（几百~几千字）差异会更显著。
- 检索层评估（recall@k）与端到端问答对比均已实现；可进一步引入 ROUGE / 人工打分做更细的回答质量评估。
- 可扩展：重排序（Rerank）、混合检索（BM25 + 向量）、更细的元数据过滤（按日期范围/档号前缀）。
