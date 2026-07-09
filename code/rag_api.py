# rag_api.py - RAG API 服务（模型常驻内存，提供 HTTP 接口）
import json
import numpy as np
import faiss
import ollama
import mysql.connector
from mysql.connector import Error
from flask import Flask, request, jsonify, render_template, Response, make_response
from config import MYSQL_CONFIG, EMBEDDING_CONFIG, GENERATION_CONFIG

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

FAISS_CONFIG = {
    "index_path": r"D:\projects\python-rag-master\python-rag-master\code\faiss_index.index",
    "id_map_path": r"D:\projects\python-rag-master\python-rag-master\code\id_map.json"
}

# ===================== 启动时加载（仅一次，常驻内存） =====================
print("🚀 正在初始化 RAG 服务...")

# 加载 FAISS 索引
faiss_idx = faiss.read_index(FAISS_CONFIG["index_path"])
with open(FAISS_CONFIG["id_map_path"], "r", encoding="utf-8") as f:
    id_map_raw = json.load(f)
id_map = {int(k): int(v) for k, v in id_map_raw.items()}
print(f"✅ FAISS 索引已加载 | 向量总数：{faiss_idx.ntotal}")

# 模型首次请求时自动加载到显存

print("🎉 RAG API 服务就绪！")


def is_general_chat(query):
    """判断是否为通用闲聊（不需要文档召回）"""
    chat_patterns = [
        "你好", "早上好", "晚上好", "再见", "谢谢",
        "你是谁", "你叫什么", "介绍自己", "你的名字",
        "今天天气", "吃饭", "哈哈", "好吧", "ok", "hi", "hello"
    ]
    query_lower = query.lower().strip()
    if len(query_lower) <= 3:  # 极短文本
        return True
    for p in chat_patterns:
        if p in query_lower:
            return True
    return False


# ===================== API 路由 =====================
@app.route("/ask", methods=["POST"])
def ask():
    """POST /ask  { "question": "你的问题" }  →  SSE 流式返回"""
    data = request.get_json()
    if not data or "question" not in data:
        return jsonify({"error": "请提供 question 字段"}), 400

    question = data["question"].strip()
    if not question:
        return jsonify({"error": "问题不能为空"}), 400

    def generate():
        yield ":ok\n\n"  # 建立 SSE 连接
        try:
            sources = []
            similarities = []

            # 闲聊 → 直接流式生成
            if is_general_chat(question):
                yield f"data: {json.dumps({'type': 'status', 'msg': '思考中...'})}\n\n"
                stream = ollama.chat(
                    model=GENERATION_CONFIG["model"],
                    messages=[{"role": "user", "content": question}],
                    stream=True
                )
                for chunk in stream:
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'sources': [], 'similarities': []})}\n\n"
                return

            # 1. 向量检索
            yield f"data: {json.dumps({'type': 'status', 'msg': '检索文档中...'})}\n\n"
            emb_resp = ollama.embeddings(model=EMBEDDING_CONFIG["ollama_model"], prompt=question)
            query_vec = np.array([emb_resp["embedding"]], dtype=np.float32)
            faiss.normalize_L2(query_vec)

            distances, indices = faiss_idx.search(query_vec, 3)
            chunk_ids = [id_map[idx] for idx in indices[0] if idx in id_map]
            similarities = [round(float(1 - d), 4) for d in distances[0][:len(chunk_ids)]]

            # 无匹配 → 流式生成
            if not chunk_ids:
                yield f"data: {json.dumps({'type': 'status', 'msg': '思考中...'})}\n\n"
                stream = ollama.chat(
                    model=GENERATION_CONFIG["model"],
                    messages=[{"role": "user", "content": question}],
                    stream=True
                )
                for chunk in stream:
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'sources': [], 'similarities': []})}\n\n"
                return

            # 2. 从 MySQL 获取原文
            conn = mysql.connector.connect(**MYSQL_CONFIG)
            cursor = conn.cursor(dictionary=True)
            placeholders = ", ".join(["%s"] * len(chunk_ids))
            cursor.execute(f"SELECT id, content FROM doc_chunks WHERE id IN ({placeholders})", chunk_ids)
            chunks = cursor.fetchall()
            cursor.close()
            conn.close()

            context = "\n\n".join([c["content"] for c in chunks])
            sources = [{"id": c["id"], "content": c["content"][:200]} for c in chunks]

            # 3. 流式生成回答
            yield f"data: {json.dumps({'type': 'status', 'msg': '生成回答中...'})}\n\n"
            prompt = f"""你是一个AI助手，优先根据参考文档回答。但如果问题与文档无关（问候、自我介绍、闲聊等），请直接忽略文档，用你自己的知识正常回答。

【参考文档】
{context}

【问题】
{question}

【回答】："""
            stream = ollama.generate(
                model=GENERATION_CONFIG["model"],
                prompt=prompt,
                stream=True
            )
            for chunk in stream:
                content = chunk.get("response", "")
                if content:
                    yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"

            yield f"data: {json.dumps({'type': 'done', 'sources': sources, 'similarities': similarities})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'msg': str(e)})}\n\n"

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )


@app.route("/health", methods=["GET"])
def health():
    """健康检查"""
    return jsonify({
        "status": "ok",
        "faiss_vectors": faiss_idx.ntotal,
        "generation_model": GENERATION_CONFIG["model"],
        "embedding_model": EMBEDDING_CONFIG["ollama_model"]
    })


@app.route("/", methods=["GET"])
def index():
    resp = make_response(render_template("index.html"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


if __name__ == "__main__":
    print("\n📡 API 地址: http://localhost:5001")
    print("💬 Web 界面: http://localhost:5001")
    print("🔍 健康检查: http://localhost:5001/health")
    print("📮 POST 接口: http://localhost:5001/ask\n")
    app.run(host="127.0.0.1", port=5001, debug=False)
