# config.py - 所有组件的连接配置（统一管理，其他文件直接引用）
import os
from pathlib import Path
from urllib.parse import urlsplit
from dotenv import load_dotenv

# 加载环境变量（可选，若后续想把密码等敏感信息放.env文件）
load_dotenv()

PROJECT_DIR = Path(__file__).resolve().parent
FAISS_CONFIG = {
    "index_path": str(PROJECT_DIR / "faiss_index.index"),
    "id_map_path": str(PROJECT_DIR / "id_map.json"),
}

# ===================== MySQL 配置 =====================
MYSQL_CONFIG = {
    "host": "127.0.0.1",       # 本地IP
    "port": 3306,              # 默认端口
    "user": "root",            # 登录账号
    "password": os.getenv("RAG_MYSQL_PASSWORD", ""),      # 你的密码
    "database": "tuya_rag",    # 你创建的数据库名
    "charset": "utf8mb4"       # 支持中文，避免乱码
}

# ===================== Milvus 配置（关键：dim改为2048） =====================
MILVUS_CONFIG = {
    "host": "127.0.0.1",
    "port": 19530,
    "collection_name": "doc_vectors",
    "dim": 2048  # 从4096改为2048，适配Qwen 1.8B的向量维度
}

# ===================== Ollama 配置 =====================
OLLAMA_CONFIG = {
    "base_url": os.getenv("OLLAMA_HOST") or "http://localhost:11434",
    "timeout": 180,
}


def create_ollama_client():
    import ollama

    host = OLLAMA_CONFIG["base_url"]
    hostname = urlsplit(host if "://" in host else "//" + host).hostname
    # Windows 系统代理可能接管回环请求，导致本地 Ollama 返回 502。
    local = hostname in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
    return ollama.Client(host=host, timeout=OLLAMA_CONFIG["timeout"], trust_env=not local)

# ===================== 生成模型配置（对话/回答） =====================
_thinking_modes = {"false": False, "true": True, "auto": None}
_thinking_mode = os.getenv("RAG_THINK", "false").strip().lower()
if _thinking_mode not in _thinking_modes:
    raise ValueError("RAG_THINK 支持 false、true 或 auto")
GENERATION_CONFIG = {
    # 生成回答用的模型
    "model": "qwen3.5:2b",
    "think": _thinking_modes[_thinking_mode],
}

# ===================== 嵌入模型配置（文本→向量） =====================
EMBEDDING_CONFIG = {
    "use_ollama": True,
    "ollama_model": "nomic-embed-text",  # 专用嵌入模型，768维向量
    "batch_size": int(os.getenv("RAG_INDEX_BATCH_SIZE", "64")),
}

# nomic-embed-text 的向量维度
MILVUS_CONFIG["dim"] = 768


# ===================== 文档处理配置 =====================
DOC_CONFIG = {
    "doc_dir": os.getenv("RAG_DOC_DIR") or str(PROJECT_DIR / "docs"),
    "chunk_size": 500,                        # 文档拆分的片段长度（中文适配）
    "chunk_overlap": 50                       # 片段重叠长度（保证上下文连贯）
}
