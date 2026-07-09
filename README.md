# RAG 本地知识库问答系统

基于 **Ollama + FAISS + MySQL + Flask** 的本地 RAG（检索增强生成）系统。支持 PDF/Word 文档导入、向量化检索、流式 AI 问答。

## ✨ 特性

- **双模型架构**：专用嵌入模型（nomic-embed-text）+ 生成模型（Qwen 系列），可独立切换
- **SSE 流式输出**：逐字实时渲染，无需等待完整回答
- **智能路由**：自动区分闲聊与知识问答，闲聊跳过文档召回
- **本地运行**：数据不出本机，支持离线使用
- **Web UI**：带耗时统计的聊天界面
- **灵活配置**：`config.py` 统一管理所有参数

## 架构

```
用户问题 → 闲聊检测 → [闲聊: 直接生成] / [知识: 嵌入→FAISS检索→MySQL取原文→生成]
                                                                        ↓
                                                                   SSE 流式输出
```

详见 [PROJECT_OVERVIEW.md](./PROJECT_OVERVIEW.md) 和 [ARCHITECTURE.md](./ARCHITECTURE.md)

## 环境要求

| 组件 | 版本/要求 |
|------|----------|
| Python | 3.10+ |
| MySQL | 8.0+ |
| Ollama | 0.24+ |
| GPU | 推荐 NVIDIA 6GB+ 显存 |
| 系统 | Windows / Linux / macOS |

## 快速开始

### 1. 安装依赖

```bash
pip install ollama mysql-connector-python flask faiss-cpu numpy PyMuPDF python-docx python-dotenv
```

### 2. 配置 MySQL

```sql
CREATE DATABASE tuya_rag;
USE tuya_rag;
CREATE TABLE doc_chunks (
    id INT AUTO_INCREMENT PRIMARY KEY,
    doc_name VARCHAR(255),
    page_num INT,
    content TEXT,
    create_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### 3. 安装并拉取模型

```bash
# 安装 Ollama: https://ollama.com

# 拉取模型
ollama pull nomic-embed-text   # 嵌入模型 (274 MB)
ollama pull qwen:1.8b          # 生成模型 (1.1 GB)

# 可选更大模型
ollama pull qwen3.5:2b         # 2.7 GB
```

### 4. 修改配置

编辑 `code/config.py`，修改数据库密码和路径：

```python
MYSQL_CONFIG = {
    "password": "你的密码",
    ...
}

DOC_CONFIG = {
    "doc_dir": "你的文档目录",
    ...
}
```

### 5. 处理文档

将 PDF/Word 文件放入 `docs/` 目录，然后：

```bash
cd code
python document_processor.py   # 解析文档 → MySQL
python vector_store.py         # 向量化 → FAISS 索引
```

### 6. 启动服务

```bash
# 确保 Ollama 在后台运行
# 启动 API
python rag_api.py
```

打开 http://localhost:5001 开始使用。

## API 接口

### POST /ask — SSE 流式问答

```bash
curl -X POST http://localhost:5001/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "什么是马克思主义？"}'
```

响应（SSE 流）：

```
data: {"type":"status","msg":"检索文档中..."}
data: {"type":"status","msg":"生成回答中..."}
data: {"type":"token","content":"马"}
data: {"type":"token","content":"克"}
...
data: {"type":"done","sources":[...],"similarities":[...]}
```

### GET /health — 健康检查

```json
{
    "status": "ok",
    "faiss_vectors": 91,
    "generation_model": "qwen:1.8b",
    "embedding_model": "nomic-embed-text"
}
```

## 项目结构

```
python-rag-master/
├── code/
│   ├── config.py              # 统一配置
│   ├── document_processor.py  # PDF/Word 解析入库
│   ├── vector_store.py        # 向量化 + FAISS 索引
│   ├── rag_retriever.py       # 命令行 RAG 问答
│   ├── rag_api.py             # Flask API + Web UI
│   ├── templates/
│   │   └── index.html         # Web 聊天界面
│   ├── faiss_index.index      # FAISS 向量索引
│   └── id_map.json            # 索引 ID 映射
├── docs/                      # 待处理文档
├── PROJECT_OVERVIEW.md        # 项目原理与架构
├── ARCHITECTURE.md            # 模型架构详解
├── CONFIG.md                  # 环境配置记录
├── STARTUP_GUIDE.md           # 启动指南
└── README.md
```

## 模型推荐

根据您的 GPU 显存选择：

| 显存 | 推荐生成模型 | 推荐嵌入模型 |
|------|-------------|-------------|
| 4 GB | qwen:1.8b | nomic-embed-text |
| 6 GB | qwen:1.8b / qwen3.5:2b | nomic-embed-text |
| 8 GB+ | qwen3.5:4b | nomic-embed-text |

> 嵌入模型 nomic-embed-text 固定 768 维，切换生成模型**不需要**重建 FAISS 索引。

## License

MIT

## 参考文档

- [Ollama](https://ollama.com)
- [FAISS](https://github.com/facebookresearch/faiss)
- [nomic-embed-text](https://ollama.com/library/nomic-embed-text)
- [Qwen](https://ollama.com/library/qwen)
