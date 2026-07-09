# RAG 项目原理与架构

## 什么是 RAG？

**RAG（Retrieval-Augmented Generation，检索增强生成）** 是一种让大语言模型（LLM）能够基于外部知识库回答问题的技术。

### 没有 RAG 的问题

```
用户："《共产党宣言》是谁写的？"
LLM：可能记错、编造、或给出过时信息
```

LLM 的知识截止于训练日期，且可能产生幻觉（hallucination）。

### 有了 RAG 之后

```
用户："《共产党宣言》是谁写的？"
  ↓ 检索
  从你的文档中找到："...马克思和恩格斯于1848年发表..."
  ↓ 增强
  把原文片段 + 问题一起送给 LLM
  ↓ 生成
LLM："由马克思和恩格斯共同撰写" ← 基于真实文档，不会乱编
```

---

## 本项目架构

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐
│   docs/      │ ──→ │   MySQL      │     │  nomic-embed-text │
│   PDF/Word   │     │   doc_chunks │ ──→ │  (嵌入模型, 768维) │
└──────────────┘     └──────────────┘     └────────┬─────────┘
                                                   │ 向量存为
┌──────────────┐                                   ↓
│   用户问题   │                          ┌──────────────────┐
│              │ ──→ 嵌入+检索 ──→        │   FAISS 索引      │
└──────────────┘                          │   (内积相似度)    │
      │                                   └────────┬─────────┘
      │ 问题 + 检索到的文档片段                     │
      ↓                                            │
┌──────────────┐                                   │
│  qwen:1.8b   │ ←─────────────────────────────────┘
│  (生成模型)   │     检索到的文档片段 + 用户问题
│              │
│ 生成回答     │
└──────┬───────┘
       │ SSE 流式
       ↓
┌──────────────┐
│  Flask API   │
│  (Web UI)    │
└──────────────┘
```

### 关键变化（相比原始项目）

| 项目 | 原始 | 当前 |
|------|------|------|
| 嵌入模型 | qwen:1.8b（2048维） | **nomic-embed-text（768维）** |
| 生成模型 | qwen:1.8b | **qwen:1.8b**（独立配置，可切换） |
| 输出方式 | 同步等待 | **SSE 流式输出** |
| 闲聊策略 | 无 | **is_general_chat() 智能路由** |

---

## 数据处理流程

### 1. 文档预处理 (`document_processor.py`)

```
PDF/Word 文件
  ↓ PyMuPDF / python-docx 读取
原始文本
  ↓ 按段落分块（每块 500 字，重叠 50 字）
文本片段 × N
  ↓ 写入 MySQL
MySQL doc_chunks 表
```

### 2. 向量索引构建 (`vector_store.py`)

```
MySQL doc_chunks 表
  ↓ 逐条读取
文本片段 × N
  ↓ Ollama + nomic-embed-text
768 维向量 × N
  ↓ FAISS IndexFlatIP 索引构建
faiss_index.index + id_map.json
```

### 3. 问答流式检索 (`rag_api.py`)

```
用户问题
  ↓ 闲聊检测 (is_general_chat)
  ├─ 闲聊 → 直接流式生成回答
  └─ 知识问题 →
       ↓ nomic-embed-text 生成问题向量
      768 维向量
       ↓ FAISS 内积相似度检索
      Top-3 相关文档 ID
       ↓ MySQL 查原文
      文档原文片段 → 拼入 Prompt
       ↓ qwen:1.8b 流式生成
      SSE 逐字推送到前端
```

---

## 核心技术组件

| 组件 | 作用 | 本项目使用 |
|------|------|------------|
| **嵌入模型** | 文字→向量，用于检索 | Ollama + nomic-embed-text（768维） |
| **生成模型** | 生成最终回答 | Ollama + qwen:1.8b |
| **向量索引** | 存储和检索向量 | FAISS IndexFlatIP（内积相似度） |
| **关系数据库** | 存储原始文本 | MySQL 8.0 |
| **文档解析** | 读取 PDF/Word | PyMuPDF + python-docx |
| **Web 接口** | SSE 流式 API + 聊天界面 | Flask |

---

## 智能问答策略

```
用户问题
  ↓
is_general_chat() 判断（长度≤3字 / 匹配闲聊关键词）
  ↓
  ├─ 是闲聊 ("你好", "你是谁", ...)  →  直接流式生成，跳过文档召回
  └─ 是知识问题                      →  RAG 召回文档 + 流式生成回答
```

---

## 可用模型列表

当前环境已下载的模型：

| 模型 | 磁盘大小 | 显存占用 | 100% GPU | 适用 |
|------|---------|---------|----------|------|
| `qwen:1.8b` | 1.1 GB | ~2.1 GB | ✓ | 生成（当前使用） |
| `qwen3.5:2b` | 2.7 GB | ~4.4 GB | ✓ | 可切换备用 |
| `qwen3.5:4b` | 3.4 GB | ~6.3 GB | ✗ (溢到 RAM) | 不推荐 |
| `nomic-embed-text` | 274 MB | ~0.6 GB | ✓ | 嵌入（专用） |

---

## 关键文件说明

| 文件 | 作用 |
|------|------|
| `code/config.py` | MySQL、Ollama、嵌入/生成模型、文档目录配置 |
| `code/document_processor.py` | PDF/Word 读取、文本拆分、写入 MySQL |
| `code/vector_store.py` | 从 MySQL 读文本、Ollama 向量化、构建 FAISS 索引 |
| `code/rag_retriever.py` | 命令行交互式 RAG 问答 |
| `code/rag_api.py` | Flask Web API + SSE 流式聊天界面 |
| `code/templates/index.html` | Web 前端页面 |
| `docs/` | 存放待处理的 PDF/Word 文档 |

---

## 性能参考（RTX 3060 6GB）

| 指标 | 值 |
|------|-----|
| 文档片段数 | 91 |
| 向量维度 | 768 |
| 向量化耗时 | ~12 秒（91条，GPU） |
| 闲聊响应耗时 | 1.5 ~ 3 秒 |
| RAG 响应耗时 | 10 ~ 50 秒（含检索+生成） |
| 生成模型显存 | ~2.1 GB / 6 GB |
| 嵌入模型显存 | ~0.6 GB（瞬时加载） |
| API 输出 | SSE 流式 |

---

## 如何扩展？

- **切换模型**：修改 `config.py` 中 `GENERATION_CONFIG["model"]`，重启服务
- **增加文档**：丢 PDF/Word 到 `docs/` → `document_processor.py` → `vector_store.py`
- **部署生产**：Flask → Gunicorn/uWSGI + Nginx
- **换向量库**：FAISS → Milvus / ChromaDB（百万级数据）
- **加对话历史**：SSE 接口增加 `history` 字段，前端做多轮上下文
- **换更大模型**：`ollama pull <model>` → 改 config → 重启
