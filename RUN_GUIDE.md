# RAG 项目本地运行方案（已配置完成）

## 项目概述

```
PDF/Word文档 → 文本拆分 → MySQL存储 → Ollama(Qwen)向量化 → FAISS索引 → 检索+生成回答
```

---

## 当前环境（已完成配置）

| 组件 | 版本/路径 | 状态 |
|------|-----------|------|
| MySQL | 8.0.46 @ `D:\mysql-8.0.46-winx64` | 账号 `root`，密码由 `RAG_MYSQL_PASSWORD` 提供, 库 `tuya_rag` 已建 |
| Ollama | 0.24.0 @ `%LOCALAPPDATA%\Programs\Ollama` | 模型 `qwen:1.8b` 已拉, 存 `D:\ollama_models` |
| Python | 3.10.1 @ `D:\Python3.10.1\python.exe` | 依赖已全装 |
| GPU | RTX 3060 Laptop 6GB | 驱动 546.30, Ollama 100% GPU |
| 索引 | FAISS, 91个向量, 2048维 | 已构建 |
| 测试文档 | `docs/共产党宣言_共产党员网.pdf` | 91个片段已入库 |

> 详细配置见 [CONFIG.md](CONFIG.md)

---

## 启动方式

### 方式 A：API 服务（推荐）

```powershell
# 1. 启动 MySQL
Start-Process "D:\mysql-8.0.46-winx64\mysql-8.0.46-winx64\bin\mysqld.exe" -WindowStyle Hidden

# 2. 启动 Ollama（任务栏打开）

# 3. 启动 API
cd d:\projects\python-rag-master\python-rag-master\code
D:\Python3.10.1\python.exe rag_api.py
```

打开浏览器访问 `http://localhost:5001`

### 方式 B：命令行交互

```powershell
cd d:\projects\python-rag-master\python-rag-master\code
D:\Python3.10.1\python.exe rag_retriever.py
```

> 必须用 `D:\Python3.10.1\python.exe`，不能用 `python`

---

## 添加新文档后重建索引

```powershell
cd d:\projects\python-rag-master\python-rag-master\code
D:\Python3.10.1\python.exe document_processor.py   # 1. 拆分入库
D:\Python3.10.1\python.exe vector_store.py         # 2. 重建向量索引
```

---

## 常见问题

| 现象 | 解决 |
|------|------|
| `ModuleNotFoundError` | 用 `D:\Python3.10.1\python.exe` 而非 `python` |
| `Can't connect to MySQL` | 执行 MySQL 启动命令 |
| `Ollama 连接失败` | 启动 Ollama |
| 端口 5000 打不开 | 改用 5001（5000 被系统占用） |

---

## 详细文档

- [环境配置总览](CONFIG.md)
- [启动教程](STARTUP_GUIDE.md)
- [项目原理与架构](PROJECT_OVERVIEW.md)
