"""FAISS 文档检索与命令行问答。"""

import json
from pathlib import Path
from threading import BoundedSemaphore, Condition

from cachetools import TTLCache, cached
import faiss
import mysql.connector
import numpy as np

from config import EMBEDDING_CONFIG, FAISS_CONFIG, GENERATION_CONFIG, MYSQL_CONFIG, create_ollama_client

OLLAMA_CLIENT = create_ollama_client()
READ_POOL_SIZE = 4
_read_slots = BoundedSemaphore(READ_POOL_SIZE)


def load_faiss_index():
    """读取 FAISS 索引，旧版索引另需读取片段 ID 映射。"""
    index_path = Path(FAISS_CONFIG["index_path"])
    if not index_path.is_file():
        raise FileNotFoundError(f"缺少索引文件 {index_path}，请先运行 vector_store.py")

    index = faiss.read_index(str(index_path))
    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("FAISS 索引必须使用内积度量")
    if isinstance(index, faiss.IndexIDMap):
        return index, None

    map_path = Path(FAISS_CONFIG["id_map_path"])
    with map_path.open(encoding="utf-8") as file:
        id_map = {int(key): int(value) for key, value in json.load(file).items()}

    if len(id_map) != index.ntotal or any(not 0 <= key < index.ntotal for key in id_map):
        raise ValueError("FAISS 索引与片段 ID 映射不匹配，请重新建库")
    return index, id_map


def _embed(model, query):
    response = OLLAMA_CLIENT.embeddings(model=model, prompt=query)
    vector = np.array([response["embedding"]], dtype=np.float32)
    if vector.size == 0 or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError("Ollama 返回了无效的查询向量")
    faiss.normalize_L2(vector)
    return vector


_recent_embedding = cached(TTLCache(maxsize=256, ttl=300), condition=Condition())(_embed)


def generate_query_embedding(query):
    """短问题的嵌入复用五分钟，同一问题的并发请求共享一次计算。"""
    model = EMBEDDING_CONFIG["ollama_model"]
    if len(query) > 4096:
        return _embed(model, query)
    return _recent_embedding(model, query).copy()


def find_similar_chunks(index, id_map, query_embedding, top_k=3):
    """以检索顺序返回 (片段 ID, 余弦相似度)。"""
    if query_embedding.shape != (1, index.d):
        raise ValueError(f"查询向量维度与 FAISS 索引不匹配，索引需要 {index.d} 维")
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")
    if not index.ntotal:
        return []
    limit = min(top_k, index.ntotal)
    if id_map is None and isinstance(index, faiss.IndexIDMap):
        # 单条查询直接用底层索引，仅转换命中的标签，避免 OpenMP 并行转换三个 ID。
        scores, positions = index.index.search(query_embedding, limit)
        stored_ids = index.id_map
        return [
            (stored_ids.at(int(pos)), float(score))
            for pos, score in zip(positions[0], scores[0]) if pos >= 0
        ]
    scores, labels = index.search(query_embedding, limit)
    if id_map is None:
        return [(int(label), float(score)) for label, score in zip(labels[0], scores[0]) if label >= 0]
    return [
        (id_map[label], float(score))
        for label, score in zip(labels[0], scores[0])
        if label >= 0 and label in id_map
    ]


def search_similar_vectors(index, id_map, query_embedding, top_k=3):
    hits = find_similar_chunks(index, id_map, query_embedding, top_k)
    scores = [round(score, 4) for _, score in hits]
    print(f"检索到 {len(hits)} 个相似片段，余弦相似度：{scores}")
    return [chunk_id for chunk_id, _ in hits]


def fetch_chunks_by_ids(chunk_ids):
    """按 FAISS 排名返回仍存在于 MySQL 中的原文片段。"""
    if not chunk_ids:
        return []
    placeholders = ", ".join(["%s"] * len(chunk_ids))
    with _read_slots, mysql.connector.connect(
        **MYSQL_CONFIG, pool_name="rag_read", pool_size=READ_POOL_SIZE,
        autocommit=True, pool_reset_session=False,
    ) as conn:
        with conn.cursor(dictionary=True) as cursor:
            cursor.execute(f"SELECT id, content FROM doc_chunks WHERE id IN ({placeholders})", chunk_ids)
            rows_by_id = {row["id"]: row for row in cursor.fetchall()}
    return [rows_by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in rows_by_id]


def get_chunks_from_mysql_by_ids(chunk_ids):
    return "\n\n".join(row["content"] for row in fetch_chunks_by_ids(chunk_ids))


def generate_answer(query, context):
    """使用生成模型回答文档相关的问题。"""
    prompt = f"""请严格基于以下文档片段回答问题，不要编造信息：

【文档片段】
{context}

【问题】
{query}

【要求】
1. 仅使用文档中的信息回答；
2. 语言简洁，逻辑清晰；
3. 如果文档中没有相关信息，直接说“文档中未找到相关信息”。

【回答】："""
    response = OLLAMA_CLIENT.generate(
        model=GENERATION_CONFIG["model"], prompt=prompt, stream=False, think=GENERATION_CONFIG["think"]
    )
    return response["response"]


def main():
    index, id_map = load_faiss_index()
    query = input("\n请输入你的问题：").strip()
    if not query:
        print("问题不能为空")
        return

    query_embedding = generate_query_embedding(query)
    chunk_ids = search_similar_vectors(index, id_map, query_embedding)
    context = get_chunks_from_mysql_by_ids(chunk_ids)
    if not context:
        print("未找到可用的文档片段")
        return

    print(f"\n问题：{query}\n\n回答：\n{generate_answer(query, context)}")


if __name__ == "__main__":
    main()
