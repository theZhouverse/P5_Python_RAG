# vector_store.py - FAISS版（无需Milvus，自动适配2048维向量）
import sys
import json
import time
import mysql.connector
from mysql.connector import Error
import ollama
import faiss
import numpy as np
from config import MYSQL_CONFIG, EMBEDDING_CONFIG

# ===================== 配置FAISS保存路径（无需改） =====================
FAISS_CONFIG = {
    "index_path": r"D:\projects\python-rag-master\python-rag-master\code\faiss_index.index",
    "id_map_path": r"D:\projects\python-rag-master\python-rag-master\code\id_map.json"
}

# ===================== 从MySQL读取文本片段 =====================
def get_chunks_from_mysql():
    try:
        conn = mysql.connector.connect(**MYSQL_CONFIG)
        cursor = conn.cursor(dictionary=True)
        query_sql = "SELECT id, content FROM doc_chunks ORDER BY id"
        cursor.execute(query_sql)
        chunks = cursor.fetchall()
        
        if not chunks:
            print("⚠️ MySQL的doc_chunks表中无文本片段！")
            sys.exit(0)
        
        print(f"✅ 从MySQL读取到 {len(chunks)} 个文本片段！")
        return chunks
    
    except Error as e:
        print(f"❌ 从MySQL读取片段失败：{e}")
        raise
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

# ===================== Ollama批量生成向量（适配Qwen 1.8B） =====================
def generate_embeddings_with_ollama_batch(texts, batch_size=10):
    """批量生成向量，打印进度，适配2048维"""
    try:
        embeddings = []
        total = len(texts)
        print(f"🔄 用Qwen 1.8B生成向量（共{total}个片段，2048维）...")
        
        for i in range(0, total, batch_size):
            batch_texts = texts[i:i+batch_size]
            for idx, text in enumerate(batch_texts):
                # 调用Ollama生成向量
                response = ollama.embeddings(
                    model=EMBEDDING_CONFIG["ollama_model"],
                    prompt=text
                )
                vec = response["embedding"]
                embeddings.append(vec)
                
                # 打印进度
                current = i + idx + 1
                print(f"   📌 已处理 {current}/{total} | 向量维度：{len(vec)}")
            time.sleep(0.5)  # 避免Ollama过载
        
        # 转换为numpy数组（FAISS要求）
        embeddings = np.array(embeddings, dtype=np.float32)
        print(f"✅ 成功生成 {len(embeddings)} 个向量 | 最终维度：{embeddings.shape[1]}")
        return embeddings
    except Exception as e:
        print(f"❌ Ollama生成向量失败：{e}")
        raise

# ===================== FAISS创建索引+保存（自动适配维度） =====================
def build_faiss_index(vectors, chunk_ids):
    """创建FAISS索引，无需配置维度，自动适配"""
    # 1. 获取向量维度（自动识别2048）
    dim = vectors.shape[1]
    print(f"📌 开始创建FAISS索引 | 向量维度：{dim}")
    
    # 2. 创建余弦相似度索引（和Milvus逻辑一致）
    index = faiss.IndexFlatIP(dim)  # IP相似度 = 归一化后的余弦相似度
    faiss.normalize_L2(vectors)     # 归一化，保证余弦相似度准确
    
    # 3. 添加向量到索引
    index.add(vectors)
    
    # 4. 保存索引到本地（持久化）
    faiss.write_index(index, FAISS_CONFIG["index_path"])
    
    # 5. 保存向量ID和MySQL chunk_id的映射（后续检索用）
    id_map = {i: chunk_ids[i] for i in range(len(chunk_ids))}
    with open(FAISS_CONFIG["id_map_path"], "w", encoding="utf-8") as f:
        json.dump(id_map, f, ensure_ascii=False)
    
    print(f"✅ FAISS索引创建成功！共{index.ntotal}个向量")
    print(f"📌 索引保存路径：{FAISS_CONFIG['index_path']}")
    print(f"📌 ID映射保存路径：{FAISS_CONFIG['id_map_path']}")

# ===================== 主函数（整合所有流程） =====================
def main():
    start_time = time.time()
    
    # 1. 读取MySQL文本片段
    chunks = get_chunks_from_mysql()
    chunk_ids = [chunk["id"] for chunk in chunks]
    contents = [chunk["content"] for chunk in chunks]
    
    # 2. 批量生成向量（Qwen 1.8B，2048维）
    vectors = generate_embeddings_with_ollama_batch(contents)
    
    # 3. 构建FAISS索引（自动适配维度）
    build_faiss_index(vectors, chunk_ids)
    
    # 4. 统计耗时
    total_time = time.time() - start_time
    print(f"\n🎉 向量入库完成（FAISS）！总耗时：{total_time:.2f}秒")
    print("💡 后续检索直接用FAISS，无需再管Milvus维度问题！")

# ===================== 执行入口 =====================
if __name__ == "__main__":
    main()

