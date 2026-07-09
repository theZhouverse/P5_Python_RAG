# config.py - 所有组件的连接配置（统一管理，其他文件直接引用）
import os
from dotenv import load_dotenv

# 加载环境变量（可选，若后续想把密码等敏感信息放.env文件）
load_dotenv()

# ===================== MySQL 配置 =====================
MYSQL_CONFIG = {
    "host": "127.0.0.1",       # 本地IP
    "port": 3306,              # 默认端口
    "user": "root",            # 登录账号
    "password": "123456",      # 你的密码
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
    "base_url": "http://localhost:11434",  # Ollama默认地址
}

# ===================== 生成模型配置（对话/回答） =====================
GENERATION_CONFIG = {
    "model": "qwen:1.8b"   # 生成回答用的模型
}

# ===================== 嵌入模型配置（文本→向量） =====================
EMBEDDING_CONFIG = {
    "use_ollama": True,
    "ollama_model": "nomic-embed-text"  # 专用嵌入模型，768维向量
}

# nomic-embed-text 的向量维度
MILVUS_CONFIG["dim"] = 768


# ===================== 文档处理配置 =====================
DOC_CONFIG = {
    "doc_dir": r"D:\projects\python-rag-master\python-rag-master\docs",  # 文档存储目录
    "chunk_size": 500,                        # 文档拆分的片段长度（中文适配）
    "chunk_overlap": 50                       # 片段重叠长度（保证上下文连贯）
}
