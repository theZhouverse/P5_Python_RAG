# RAG 项目启动教程

## 方式 A：API 服务（推荐，模型常驻显存）

### 1. 启动 MySQL 和 Ollama

```powershell
# 启动 MySQL
Start-Process "D:\mysql-8.0.46-winx64\mysql-8.0.46-winx64\bin\mysqld.exe" -WindowStyle Hidden

# 启动 Ollama（任务栏搜索打开，或用命令）
Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama app.exe"
```

### 2. 启动 API 服务

```powershell
cd d:\projects\python-rag-master\python-rag-master\code
D:\Python3.10.1\python.exe rag_api.py
```

启动后：

| 地址 | 用途 |
|------|------|
| `http://localhost:5001` | Web 聊天界面 |
| `http://localhost:5001/health` | 健康检查 |
| `POST http://localhost:5001/ask` | API 接口 |

### 3. 调用 API 示例

```powershell
$body = @{question="共产党宣言的核心思想"} | ConvertTo-Json
Invoke-RestMethod -Uri http://localhost:5001/ask -Method Post -Body $body -ContentType "application/json"
```

```python
import requests
r = requests.post("http://localhost:5001/ask", json={"question": "你的问题"})
print(r.json()["answer"])
```

> 模型常驻显存，可无限次提问，无需重新加载。闲聊类问题自动用模型自身知识，文档问题自动走RAG召回。

---

## 方式 B：命令行交互

```powershell
cd d:\projects\python-rag-master\python-rag-master\code
D:\Python3.10.1\python.exe rag_retriever.py
```

> 必须用完整路径 `D:\Python3.10.1\python.exe`

---

## 添加新文档后重建索引

```powershell
cd d:\projects\python-rag-master\python-rag-master\code
D:\Python3.10.1\python.exe document_processor.py   # 1. 拆分入库 MySQL
D:\Python3.10.1\python.exe vector_store.py         # 2. 重建 FAISS 索引
```

---

## 常见问题

| 现象 | 原因 | 解决 |
|------|------|------|
| `ModuleNotFoundError` | 用了错误的 python | 改用 `D:\Python3.10.1\python.exe` |
| `Can't connect to MySQL` | MySQL 没启动 | 执行步骤 1 启动命令 |
| `Ollama 连接失败` | Ollama 没启动 | 启动 Ollama |
| 应答全是文档内容 | 正常！闲聊类问题会自动切换 | 试说"你好"验证 |

---

## 相关文档

- [环境配置总览](CONFIG.md) — MySQL/Ollama/Python/GPU 所有配置项
- [项目原理与架构](PROJECT_OVERVIEW.md) — RAG 原理、架构图、技术要点
