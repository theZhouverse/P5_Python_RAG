# rag_retriever.py - 完整RAG检索问答（FAISS+Qwen 1.8B）
import json
import numpy as np
import faiss
import ollama
import mysql.connector
from mysql.connector import Error
from config import MYSQL_CONFIG, EMBEDDING_CONFIG

# ===================== FAISS配置（和vector_store.py一致） =====================
FAISS_CONFIG = {
    "index_path": r"D:\projects\python-rag-master\python-rag-master\code\faiss_index.index",
    "id_map_path": r"D:\projects\python-rag-master\python-rag-master\code\id_map.json"
}

# ===================== 1. 加载FAISS索引和ID映射 =====================
def load_faiss_index():
    """加载已保存的FAISS索引和向量-ID映射"""
    try:
        # 加载索引
        index = faiss.read_index(FAISS_CONFIG["index_path"])
        # 加载ID映射（FAISS索引ID → MySQL的chunk_id）
        with open(FAISS_CONFIG["id_map_path"], "r", encoding="utf-8") as f:
            id_map = json.load(f)
        # 转换为int（JSON保存的是字符串）
        id_map = {int(k): int(v) for k, v in id_map.items()}
        
        print(f"✅ 加载FAISS索引成功 | 向量总数：{index.ntotal}")
        return index, id_map
    except Exception as e:
        print(f"❌ 加载FAISS索引失败：{e}")
        raise

# ===================== 2. 生成提问的向量（Qwen 1.8B） =====================
def generate_query_embedding(query):
    """将用户提问转为2048维向量"""
    try:
        response = ollama.embeddings(
            model=EMBEDDING_CONFIG["ollama_model"],
            prompt=query
        )
        # 转换为numpy数组（FAISS要求）
        query_embedding = np.array([response["embedding"]], dtype=np.float32)
        # 归一化（和入库时保持一致）
        faiss.normalize_L2(query_embedding)
        return query_embedding
    except Exception as e:
        print(f"❌ 生成提问向量失败：{e}")
        raise

# ===================== 3. FAISS检索相似向量 =====================
def search_similar_vectors(index, id_map, query_embedding, top_k=3):
    """检索最相似的top_k个向量（默认3个）"""
    try:
        # 检索：返回距离（相似度）和FAISS索引ID
        distances, indices = index.search(query_embedding, top_k)
        # 转换为MySQL的chunk_id
        chunk_ids = [id_map[idx] for idx in indices[0] if idx in id_map]
        # 打印检索结果
        print(f"\n🔍 检索到{len(chunk_ids)}个相似片段 | 相似度：{[1-d for d in distances[0]]}")
        return chunk_ids
    except Exception as e:
        print(f"❌ 检索相似向量失败：{e}")
        raise

# ===================== 4. 从MySQL获取原文 =====================
def get_chunks_from_mysql_by_ids(chunk_ids):
    """根据chunk_id从MySQL获取原文片段"""
    try:
        conn = mysql.connector.connect(**MYSQL_CONFIG)
        cursor = conn.cursor(dictionary=True)
        # 拼接查询SQL（批量查多个ID）
        placeholders = ", ".join(["%s"] * len(chunk_ids))
        query_sql = f"SELECT id, content FROM doc_chunks WHERE id IN ({placeholders})"
        cursor.execute(query_sql, chunk_ids)
        chunks = cursor.fetchall()
        
        # 拼接原文（作为回答的上下文）
        context = "\n\n".join([chunk["content"] for chunk in chunks])
        print(f"✅ 获取原文成功 | 总长度：{len(context)}字")
        return context
    except Error as e:
        print(f"❌ 从MySQL获取原文失败：{e}")
        raise
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

# ===================== 5. Qwen 1.8B生成回答（基于原文） =====================
def generate_answer(query, context):
    """基于检索到的原文，生成精准回答"""
    # 精心设计的Prompt（减少幻觉，强制基于原文回答）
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
    
    try:
        print("\n🤖 正在生成回答（Qwen 1.8B）...")
        response = ollama.generate(
            model=EMBEDDING_CONFIG["ollama_model"],
            prompt=prompt,
            stream=False  # 非流式输出，新手友好
        )
        return response["response"]
    except Exception as e:
        print(f"❌ 生成回答失败：{e}")
        raise

# ===================== 主函数：串联全流程 =====================
def main():
    # 1. 加载FAISS索引
    index, id_map = load_faiss_index()
    
    # 2. 接收用户提问
    query = input("\n💬 请输入你的问题：")
    if not query:
        print("❌ 问题不能为空！")
        return
    
    # 3. 生成提问向量
    query_embedding = generate_query_embedding(query)
    
    # 4. 检索相似向量
    chunk_ids = search_similar_vectors(index, id_map, query_embedding)
    if not chunk_ids:
        print("❌ 未检索到相似片段！")
        return
    
    # 5. 获取原文
    context = get_chunks_from_mysql_by_ids(chunk_ids)
    
    # 6. 生成回答
    answer = generate_answer(query, context)
    
    # 7. 打印最终结果
    print("\n" + "="*50)
    print(f"💡 问题：{query}")
    print(f"\n✅ 回答：\n{answer}")
    print("="*50)

# ===================== 执行入口 =====================
if __name__ == "__main__":
    main()

