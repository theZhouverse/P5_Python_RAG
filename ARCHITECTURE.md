# 项目模型与架构详解

## 一、系统全景架构

```
┌─────────────────────────────────────────────────────────────────┐
│                         客户端（浏览器）                         │
│                    http://localhost:5001                        │
└────────────────────────────┬────────────────────────────────────┘
                             │ HTTP/SSE
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Flask API Server (:5001)                      │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │  GET /       │  │  POST /ask   │  │  GET /health         │  │
│  │  Web 界面    │  │  SSE 流式   │  │  健康检查             │  │
│  └──────────────┘  └──────┬───────┘  └──────────────────────┘  │
│                           │                                      │
│          ┌────────────────┼────────────────┐                    │
│          ▼                ▼                ▼                    │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐           │
│  │ 闲聊路由     │ │ 嵌入+检索    │ │  MySQL 查询  │           │
│  │ is_general   │ │ nomic-embed  │ │ doc_chunks   │           │
│  │ _chat()      │ │ + FAISS      │ │              │           │
│  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘           │
│         │                │                │                     │
│         └────────────────┼────────────────┘                    │
│                          ▼                                      │
│               ┌──────────────────┐                             │
│               │  Prompt 拼接     │                             │
│               └────────┬─────────┘                             │
│                        ▼                                        │
│               ┌──────────────────┐                             │
│               │ qwen:1.8b 生成   │ ← 可切换 qwen3.5:2b         │
│               │ ollama.generate() │                             │
│               └────────┬─────────┘                             │
│                        │ stream=True                            │
│                        ▼                                        │
│               ┌──────────────────┐                             │
│               │ SSE 逐字推送     │                             │
│               │ text/event-stream│                             │
│               └──────────────────┘                             │
└─────────────────────────────────────────────────────────────────┘
                             ▲
                             │ HTTP (localhost:11434)
                             │
┌─────────────────────────────────────────────────────────────────┐
│                      Ollama Server (:11434)                      │
│                                                                  │
│  ┌──────────────────────┐    ┌──────────────────────┐          │
│  │  nomic-embed-text    │    │  qwen:1.8b           │          │
│  │  768 维嵌入向量      │    │  文本生成             │          │
│  │  ~600 MB 显存        │    │  ~2.1 GB 显存         │          │
│  └──────────────────────┘    └──────────────────────┘          │
│                                                                  │
│  备选模型（已下载，随时可切换）：                                │
│  ┌──────────────────────┐    ┌──────────────────────┐          │
│  │  qwen3.5:2b          │    │  qwen3.5:4b          │          │
│  │  ~4.4 GB 显存        │    │  ~6.3 GB (溢RAM)     │          │
│  └──────────────────────┘    └──────────────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

---

## 二、核心设计决策

### 2.1 为什么嵌入和生成模型分离？

| 统一模型（旧方案） | 分离模型（当前方案） |
|---|---|
| qwen:1.8b 既做嵌入又做生成 | nomic-embed-text 做嵌入, qwen:1.8b 做生成 |
| 向量维度 2048（1.8B 弱模型） | 向量维度 768（专用嵌入模型，质量更高） |
| 通用模型做嵌入不够专业 | 专用嵌入模型，检索精度更高 |
| 无法独立升级 | 嵌入/生成可独立切换 |

### 2.2 为什么选择 nomic-embed-text？

| 对比项 | nomic-embed-text | 通用模型做嵌入 |
|--------|-----------------|---------------|
| 向量维度 | 768（紧凑高效） | 2048（冗余） |
| 模型大小 | 274 MB | 1.1 GB+ |
| 嵌入质量 | 专业训练，MTEB 排名高 | 通才，嵌入不够精准 |
| GPU 占用 | ~600 MB | ~2.1 GB |
| 速度 | 快 | 较慢 |

### 2.3 为什么当前用 qwen:1.8b 做生成？

RTX 3060 Laptop 只有 **6GB 显存**，nomic-embed-text 占用 ~600MB 后剩余 ~5.4GB。

| 候选模型 | 显存占用 | 能全放 GPU？ | 速度 | 质量 |
|----------|---------|-------------|------|------|
| qwen:1.8b | ~2.1 GB | ✓ | 快 | 一般 |
| qwen3.5:2b | ~4.4 GB | ✓ | 中 | 较好 |
| qwen3.5:4b | ~6.3 GB | ✗ (溢到 RAM) | 慢 | 好 |

在 6GB 显存约束下，qwen:1.8b 是速度最优解。需要更好质量时可通过 `config.py` 切换为 qwen3.5:2b。

### 2.4 为什么用 SSE 而不是 WebSocket？

| 对比 | SSE | WebSocket |
|------|-----|-----------|
| 方向 | 服务器→客户端单向 | 双向 |
| 协议 | HTTP，复用现有基础设施 | 独立协议 |
| 实现 | 标准 EventSource / fetch | 复杂 |
| 本场景 | 只需服务端推送回答，完美匹配 | 过度设计 |

---

## 三、数据流详解

### 3.1 闲聊路径（快速通道）

```
用户输入："你好"
  │
  ├─ is_general_chat("你好") → True
  │  (判断逻辑: len≤3 或 匹配关键词列表)
  │
  ├─ yield "思考中..."
  │
  ├─ ollama.chat(stream=True) → qwen:1.8b
  │
  └─ SSE 逐 token 推送 + "done" 事件
     
耗时: 通常 1.5 ~ 3 秒（仅生成，无检索）
```

### 3.2 RAG 检索路径

```
用户输入："什么是马克思主义"
  │
  ├─ is_general_chat() → False
  │
  ├─ yield "检索文档中..."
  │
  ├─ ollama.embeddings("什么是马克思主义") → nomic-embed-text
  │  产出: 768 维浮点向量
  │
  ├─ faiss.normalize_L2() + faiss_idx.search(k=3)
  │  产出: [chunk_id_42, chunk_id_17, chunk_id_58]
  │  相似度: [0.3319, 0.3218, 0.3150]
  │
  ├─ MySQL: SELECT content FROM doc_chunks WHERE id IN (42, 17, 58)
  │  产出: 3 段原文
  │
  ├─ yield "生成回答中..."
  │
  ├─ Prompt 拼接:
  │  ┌────────────────────────────────────┐
  │  │ 你是一个AI助手，优先根据参考文档回答...│
  │  │ 【参考文档】                         │
  │  │ 文档1... 文档2... 文档3...           │
  │  │ 【问题】                             │
  │  │ 什么是马克思主义                      │
  │  │ 【回答】：                           │
  │  └────────────────────────────────────┘
  │
  ├─ ollama.generate(prompt, stream=True) → qwen:1.8b
  │
  └─ SSE 逐 token 推送 + 来源标注 + "done"
     
耗时: 10 ~ 50 秒（嵌入 0.5s + 检索 <0.1s + 生成 10~50s）
```

### 3.3 SSE 数据格式

```
:ok                                    ← 连接建立

data: {"type":"status","msg":"检索文档中..."}

data: {"type":"status","msg":"生成回答中..."}

data: {"type":"token","content":"马"}

data: {"type":"token","content":"克"}

data: {"type":"token","content":"思"}

...

data: {"type":"done","sources":[...],"similarities":[...]}
```

---

## 四、组件详解

### 4.1 config.py — 统一配置中心

```python
# 数据库连接
MYSQL_CONFIG = { host, port, user, password, database, charset }

# 嵌入模型（文本→向量）
EMBEDDING_CONFIG = {
    "use_ollama": True,
    "ollama_model": "nomic-embed-text"   # 768维
}

# 生成模型（向量→回答）
GENERATION_CONFIG = {
    "model": "qwen:1.8b"                 # 可任意切换
}

# 文档处理
DOC_CONFIG = {
    "doc_dir": "...",
    "chunk_size": 500,
    "chunk_overlap": 50
}
```

### 4.2 document_processor.py — 文档入库

```
PDF → PyMuPDF (fitz)  → 按页提取文本
Word → python-docx     → 按段落提取文本
      ↓
按 chunk_size=500 字符拆分（重叠 50 字符）
      ↓
写入 MySQL doc_chunks 表
  id | doc_name | page_num | content | create_time
```

### 4.3 vector_store.py — 向量化 + 索引

```
1. 从 MySQL 读取所有 doc_chunks
2. 对每条 content 调用 ollama.embeddings(model="nomic-embed-text")
3. 收集所有向量 → numpy array (N × 768)
4. 构建 FAISS IndexFlatIP (内积索引)
5. 保存到磁盘: faiss_index.index + id_map.json
```

### 4.4 rag_api.py — API 服务

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 聊天 Web 界面 |
| `/ask` | POST | SSE 流式问答 `{"question": "..."}` |
| `/health` | GET | 健康检查（模型/索引状态） |

---

## 五、GPU 显存管理

### 5.1 当前显存分配

```
6 GB 专用显存 (RTX 3060 Laptop)
├─ ~2.1 GB  qwen:1.8b（生成模型，常驻）
├─ ~0.6 GB  nomic-embed-text（嵌入模型，调用时加载）
├─ ~0.1 GB  FAISS 向量缓存
└─ ~3.2 GB  空闲
```

### 5.2 模型加载/卸载机制

- **生成模型**：首次请求时 Ollama 自动加载到显存，之后常驻
- **嵌入模型**：每次嵌入请求时加载，用完后保持一段时间后自动卸载
- **持久化**：Ollama 默认 keep-alive 5 分钟，期间模型保持在显存

### 5.3 模型切换注意事项

切换生成模型只需修改 `GENERATION_CONFIG["model"]`，重启 API 即可，不影响 FAISS 索引。

切换嵌入模型需要：
1. 修改 `EMBEDDING_CONFIG["ollama_model"]` 和 `MILVUS_CONFIG["dim"]`
2. 重新运行 `vector_store.py` 重建 FAISS 索引
3. 重启 API

### 5.4 已测试的模型配置

| 环境 | GPU | 生成模型 | 嵌入模型 | 效果 |
|------|-----|---------|----------|------|
| RTX 3060 6GB | 驱动 546.30 | qwen:1.8b | nomic-embed-text | 速度最优 |
| RTX 3060 6GB | 驱动 546.30 | qwen3.5:2b | nomic-embed-text | 质量更好，稍慢 |
| RTX 3060 6GB | 驱动 546.30 | qwen3.5:4b | nomic-embed-text | 70% 溢到 RAM，不推荐 |

---

## 六、前端流式渲染

### 6.1 核心技术

- **fetch + ReadableStream**：读取 SSE 流
- **TextDecoder**：解码 UTF-8 字节流
- **逐 token 更新 DOM**：每个 token 到达即追加到页面
- **唯一 ID 隔离**：每次请求用独立 `stream_N` ID，避免多轮并发错位

### 6.2 关键实现

```javascript
async function ask() {
    var startTime = Date.now();
    var myId = 'stream_' + (++reqCounter);       // 唯一 ID
    var target = document.getElementById(myId);   // 持有自己的 DOM 引用

    var res = await fetch('/ask', { method:'POST', body:... });
    var reader = res.body.getReader();            // SSE 读取器
    
    while (true) {
        var chunk = await reader.read();
        if (chunk.done) break;
        // 解析 data: {...} 事件
        // type=status → 显示状态
        // type=token  → 追加文字
        // type=done   → 显示耗时 + 来源
    }
}
```

---

## 七、扩展路线

### 7.1 短期优化

- [ ] 前端增加对话历史（多轮上下文）
- [ ] 增加模型选择下拉框（运行时切换）
- [ ] RAG 检索结果重排序（reranker）

### 7.2 中期升级

- [ ] 换用 ChromaDB / Qdrant 替代 FAISS（持久化更好）
- [ ] Flask → FastAPI（异步支持）
- [ ] 添加引用标注（答案中标注来源文档）

### 7.3 长期演进

- [ ] 混合检索：关键词 BM25 + 向量相似度
- [ ] Agent 模式：多步推理 + 工具调用
- [ ] 多模态：图片 + PDF 图表理解
