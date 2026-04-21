# PDF 知识图谱加工工具

面向数据工程场景的轻量级本地 Web 工作台，聚焦 `PDF 解析 -> 实体关系抽取 -> 消歧融合 -> 入图谱` 全流程，并提供阶段可视化、低置信度复核、任务历史和 Neo4j Aura 增量写入。

## 技术栈

- `Python + Streamlit + SQLite`
- `Docling`：PDF 解析与 OCR
- `RDFLib`：OWL/RDF 本体解析
- `Instructor + OpenAI 兼容接口`：结构化知识抽取
- `Splink + DuckDB`：实体消歧融合
- `Neo4j Python Driver`：写入 Neo4j Aura

## 快速开始

1. 创建虚拟环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

2. 安装基础层依赖：

```bash
pip install -e '.[dev]'
```

3. 按需安装增强能力：

```bash
# 可选：Docling + OCR
pip install -e '.[ocr]'

# 可选：Splink 融合引擎
pip install -e '.[fusion]'
```

4. 配置环境变量：

```bash
cp .env.example .env
```

5. 启动应用：

```bash
streamlit run app.py
```

## 环境变量

- `NEO4J_URI`
- `NEO4J_USERNAME`
- `NEO4J_PASSWORD`
- `NEO4J_DATABASE`
- `LLM_PROVIDER_NAME`
- `LLM_BASE_URL`
- `LLM_API_KEY`
- `LLM_MODEL`
- `LLM_EXTRA_HEADERS_JSON`
- `LLM_TEMPERATURE`
- `LLM_MAX_TOKENS`
- `LLM_TIMEOUT_S`

应用只从环境变量读取 Aura 连接信息，不会把密钥写入代码。
如果补齐 `LLM_*` 环境变量，应用启动时会自动把真实模型配置同步到系统设置和任务中心，无需手动再录一遍。

## 运行说明

- 工作数据默认存储在本地 `data/` 目录。
- 第一阶段只支持 PDF。
- 在 `Python 3.14` 下，应用默认按能力探测自动降级：
  - 未安装 `docling` 时，PDF 解析自动退回 `pypdf`
  - 未安装或不兼容 `splink` 时，消歧融合自动退回启发式匹配
  - 抽取优先走 `Instructor`，失败时退回普通 JSON completion + Pydantic 校验
- “系统设置”页会显示当前依赖能力、自检结果、模型最小调用测试和 Aura 连通性测试。
