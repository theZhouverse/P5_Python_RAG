from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import mysql.connector
from mysql.connector import Error
import ollama
import faiss
import numpy as np

from config import EMBEDDING_CONFIG, FAISS_CONFIG, MYSQL_CONFIG, create_ollama_client


MYSQL_FETCH_SIZE = 512


@contextmanager
def _open_chunk_cursor():
    conn = mysql.connector.connect(**MYSQL_CONFIG)
    try:
        cursor = conn.cursor(dictionary=True, buffered=False)
        try:
            yield conn, cursor
        finally:
            with suppress(Error):
                cursor.close()
    finally:
        with suppress(Error):
            conn.close()


def get_chunks_from_mysql():
    with _open_chunk_cursor() as (_, cursor):
        cursor.execute("SELECT id, content FROM doc_chunks ORDER BY id")
        return cursor.fetchall()


def _create_batch_embedder():
    model = EMBEDDING_CONFIG["ollama_model"]
    client = create_ollama_client()
    embed = getattr(client, "embed", None)

    def embed_batch(batch):
        nonlocal embed
        if embed is not None:
            try:
                response_vectors = embed(model=model, input=batch, truncate=False)["embeddings"]
            except ollama.ResponseError as error:
                # 路由不存在的 404 与模型不存在的 404 使用不同的响应正文。
                if error.status_code != 404 or error.error.strip() != "404 page not found":
                    raise
                embed = None
        if embed is None:
            response_vectors = [client.embeddings(model=model, prompt=text)["embedding"] for text in batch]

        vectors = np.asarray(response_vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(batch) or vectors.shape[1] == 0:
            raise ValueError("Ollama 返回的向量数量或形状与本批输入不符")
        return vectors

    return embed_batch


def generate_embeddings_with_ollama_batch(texts, batch_size=None):
    """按输入顺序返回所有向量。索引构建入口直接消费每批向量。"""
    if batch_size is None:
        batch_size = EMBEDDING_CONFIG["batch_size"]
    if batch_size <= 0:
        raise ValueError("批量大小必须大于 0")
    total = len(texts)
    if total == 0:
        raise ValueError("没有可生成向量的文本")

    embed_batch = _create_batch_embedder()
    embeddings = None
    for start in range(0, total, batch_size):
        batch = texts[start:start + batch_size]
        vectors = embed_batch(batch)
        if embeddings is None:
            embeddings = np.empty((total, vectors.shape[1]), dtype=np.float32)
        if vectors.shape[1] != embeddings.shape[1]:
            raise ValueError("Ollama 返回的向量维度在不同批次之间不一致")
        end = start + len(batch)
        embeddings[start:end] = vectors
        print(f"已处理 {end}/{total} 个片段")
    return embeddings


def _add_vector_batch(index, vectors, ids):
    vectors = np.asarray(vectors, dtype=np.float32, order="C")
    if vectors.ndim != 2 or not all(vectors.shape) or len(vectors) != len(ids):
        raise ValueError("向量必须是非空的二维数组，且行数必须与片段 ID 数量一致")
    if not np.isfinite(vectors).all():
        raise ValueError("向量包含非有限数值")
    if not np.any(vectors, axis=1).all():
        raise ValueError("向量不能全为零")
    if np.any(ids < 0):
        raise ValueError("片段 ID 必须为非负整数")
    if index is None:
        index = faiss.IndexIDMap(faiss.IndexFlatIP(vectors.shape[1]))
    elif vectors.shape[1] != index.d:
        raise ValueError("Ollama 返回的向量维度在不同批次之间不一致")

    faiss.normalize_L2(vectors)
    index.add_with_ids(vectors, ids)
    return index


def _publish_index(index):
    index_path = Path(FAISS_CONFIG["index_path"])
    with TemporaryDirectory(dir=index_path.parent) as index_dir:
        pending_index = Path(index_dir) / index_path.name
        faiss.write_index(index, str(pending_index))
        pending_index.replace(index_path)
    print(f"已创建 FAISS 索引，共 {index.ntotal} 个 {index.d} 维向量")
    print(f"索引路径 {index_path}")


def build_faiss_index(vectors, chunk_ids):
    """一次替换索引文件，将归一化向量与 MySQL 片段 ID 一起保存。"""
    ids = np.asarray(chunk_ids, dtype=np.int64)
    if ids.ndim != 1 or len(set(ids)) != len(ids):
        raise ValueError("片段 ID 必须为不重复的非负整数")
    _publish_index(_add_vector_batch(None, vectors, ids))


def main():
    start_time = time.perf_counter()
    batch_size = EMBEDDING_CONFIG["batch_size"]
    if batch_size <= 0:
        raise ValueError("批量大小必须大于 0")

    fetch_size = ((MYSQL_FETCH_SIZE + batch_size - 1) // batch_size) * batch_size
    index = None
    embed_batch = None
    last_id = -1
    next_progress = 1000
    with _open_chunk_cursor() as (conn, cursor):
        conn.start_transaction(consistent_snapshot=True, isolation_level="REPEATABLE READ", readonly=True)
        while True:
            # 每次读完一页，避免 MySQL 在 Ollama 生成向量时继续往连接写数据。
            cursor.execute(
                "SELECT id, content FROM doc_chunks WHERE id > %s ORDER BY id LIMIT %s",
                (last_id, fetch_size),
            )
            chunks = cursor.fetchmany(fetch_size)
            if not chunks:
                break
            ids = np.fromiter((chunk["id"] for chunk in chunks), dtype=np.int64, count=len(chunks))
            if ids[0] <= last_id or np.any(ids[1:] <= ids[:-1]):
                raise ValueError("MySQL 片段 ID 必须严格递增")
            if embed_batch is None:
                embed_batch = _create_batch_embedder()

            for start in range(0, len(chunks), batch_size):
                end = start + batch_size
                texts = [chunk["content"] for chunk in chunks[start:end]]
                index = _add_vector_batch(index, embed_batch(texts), ids[start:end])

            if index.ntotal >= next_progress:
                print(f"已索引 {index.ntotal} 个片段")
                next_progress = index.ntotal + 1000
            last_id = int(ids[-1])
            if len(chunks) < fetch_size:
                break

    if index is None:
        print("MySQL 的 doc_chunks 表中没有文本片段")
        return
    _publish_index(index)
    print(f"向量入库完成，耗时 {time.perf_counter() - start_time:.2f} 秒")


if __name__ == "__main__":
    main()

