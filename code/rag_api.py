"""基于 Flask 和 SSE 的文档问答服务。"""

import json
from contextlib import closing

from flask import Flask, Response, jsonify, make_response, render_template, request

from config import EMBEDDING_CONFIG, GENERATION_CONFIG
from rag_retriever import (
    OLLAMA_CLIENT,
    fetch_chunks_by_ids,
    find_similar_chunks,
    generate_query_embedding,
    load_faiss_index,
)

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
faiss_idx, id_map = load_faiss_index()

GENERAL_CHAT_PHRASES = {
    "你好", "早上好", "晚上好", "再见", "谢谢",
    "你是谁", "你叫什么", "介绍自己", "你的名字",
    "今天天气", "吃饭", "哈哈", "好吧", "ok", "hi", "hello",
}


def ollama_chat_stream(messages, model):
    return OLLAMA_CLIENT.chat(
        model=model, messages=messages, stream=True, think=GENERATION_CONFIG["think"],
        options={"num_ctx": 4096},
    )


def ollama_generate_stream(prompt, model):
    return OLLAMA_CLIENT.generate(
        model=model, prompt=prompt, stream=True, think=GENERATION_CONFIG["think"],
        options={"num_ctx": 4096},
    )


def is_general_chat(query):
    """仅将独立问候和闲聊短语直接交给生成模型。"""
    return query.casefold().strip(" \t\r\n.!?。！？～~") in GENERAL_CHAT_PHRASES


def sse(event_type, **payload):
    data = json.dumps({"type": event_type, **payload}, ensure_ascii=False)
    return f"data: {data}\n\n"


def stream_chat(question):
    yield sse("status", msg="思考中...")
    messages = [{"role": "user", "content": question}]
    with closing(ollama_chat_stream(messages, GENERATION_CONFIG["model"])) as stream:
        for chunk in stream:
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield sse("token", content=content)
    yield sse("done", sources=[], similarities=[])


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("question"), str):
        return jsonify({"error": "请提供字符串类型的 question 字段"}), 400

    question = data["question"].strip()
    if not question:
        return jsonify({"error": "问题不能为空"}), 400

    def generate():
        yield ":ok\n\n"
        try:
            if is_general_chat(question):
                yield from stream_chat(question)
                return

            yield sse("status", msg="检索文档中...")
            query_vector = generate_query_embedding(question)
            hits = find_similar_chunks(faiss_idx, id_map, query_vector)
            scores_by_id = dict(hits)
            chunks = fetch_chunks_by_ids(list(scores_by_id))
            if not chunks:
                yield from stream_chat(question)
                return

            context = "\n\n".join(chunk["content"] for chunk in chunks)
            sources = [{"id": chunk["id"], "content": chunk["content"][:200]} for chunk in chunks]
            similarities = [round(scores_by_id[chunk["id"]], 4) for chunk in chunks]
            prompt = f"""你是一个AI助手，优先根据参考文档回答。但如果问题与文档无关（问候、自我介绍、闲聊等），请直接忽略文档，用你自己的知识正常回答。

【参考文档】
{context}

【问题】
{question}

【回答】："""
            yield sse("status", msg="生成回答中...")
            with closing(ollama_generate_stream(prompt, GENERATION_CONFIG["model"])) as stream:
                for chunk in stream:
                    content = chunk.get("response", "")
                    if content:
                        yield sse("token", content=content)
            yield sse("done", sources=sources, similarities=similarities)
        except Exception as error:
            app.logger.exception("处理问答请求失败")
            yield sse("error", msg=str(error))

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "faiss_vectors": faiss_idx.ntotal,
        "generation_model": GENERATION_CONFIG["model"],
        "embedding_model": EMBEDDING_CONFIG["ollama_model"],
    })


@app.route("/", methods=["GET"])
def index():
    response = make_response(render_template("index.html"))
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response


if __name__ == "__main__":
    print("RAG 问答服务 http://localhost:5001")
    app.run(host="127.0.0.1", port=5001, debug=False, threaded=True)
