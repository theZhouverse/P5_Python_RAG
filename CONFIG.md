# 当前环境配置总览

## MySQL

| 项目 | 值 |
|------|-----|
| 版本 | 8.0.46 (绿色版) |
| 安装路径 | `D:\mysql-8.0.46-winx64\mysql-8.0.46-winx64` |
| 配置文件 | `D:\mysql-8.0.46-winx64\mysql-8.0.46-winx64\my.ini` |
| 端口 | 3306 |
| root 密码 | 通过 `RAG_MYSQL_PASSWORD` 设置，可写入本地 `code/.env` |
| 数据库 | tuya_rag |
| 表 | doc_chunks (id, doc_name, page_num, content, create_time) |
| 启动方式 | `Start-Process "D:\mysql-8.0.46-winx64\mysql-8.0.46-winx64\bin\mysqld.exe" -WindowStyle Hidden` |

## Ollama

| 项目 | 值 |
|------|-----|
| 版本 | 0.24.0 (降级，为兼容 NVIDIA 驱动 546.30) |
| 安装路径 | `C:\Users\ZhouXO\AppData\Local\Programs\Ollama` |
| 模型存储 | `D:\ollama_models` (环境变量 OLLAMA_MODELS) |
| 当前模型 | qwen:1.8b (1.1 GB 磁盘, ~2.1 GB 显存) |
| 启动方式 | 任务栏打开或 `Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama app.exe"` |
| 开机自启 | 已关闭 |

## GPU

| 项目 | 值 |
|------|-----|
| 型号 | NVIDIA GeForce RTX 3060 Laptop GPU |
| 显存 | 6 GB |
| 驱动版本 | 546.30 |
| Ollama 使用 | 100% GPU |
| 温度 | ~35°C (低负载) |

## Python

| 项目 | 值 |
|------|-----|
| 版本 | 3.10.1 |
| 路径 | `D:\Python3.10.1\python.exe` |
| 已装依赖 | ollama, faiss-cpu, mysql-connector-python, PyMuPDF, python-docx, flask, requests, numpy, langchain 系列 |

## 项目路径

| 项目 | 路径 |
|------|------|
| 项目根目录 | `d:\projects\python-rag-master\python-rag-master` |
| 代码目录 | `d:\projects\python-rag-master\python-rag-master\code` |
| 文档目录 | `d:\projects\python-rag-master\python-rag-master\docs` |
| FAISS 索引 | `d:\projects\python-rag-master\python-rag-master\code\faiss_index.index` |
| ID 映射 | `d:\projects\python-rag-master\python-rag-master\code\id_map.json` |
