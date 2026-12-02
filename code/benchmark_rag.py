"""测量真实问题的检索延迟，可选测量网页接口的首字及完整回答时间。"""

import argparse
import json
from time import perf_counter

import numpy as np

from rag_retriever import fetch_chunks_by_ids, find_similar_chunks, generate_query_embedding, load_faiss_index


def measure_retrieval(index, mapping, question):
    start = perf_counter()
    vector = generate_query_embedding(question)
    embedded = perf_counter()
    hits = find_similar_chunks(index, mapping, vector)
    searched = perf_counter()
    rows = fetch_chunks_by_ids([chunk_id for chunk_id, _ in hits])
    end = perf_counter()
    return len(rows), np.array([embedded - start, searched - embedded, end - searched, end - start]) * 1000


def measure_answer(question):
    from rag_api import app

    start = perf_counter()
    first = None
    with app.test_client().post("/ask", json={"question": question}, buffered=False) as response:
        for frame in response.response:
            if not frame.startswith(b"data:"):
                continue
            event = json.loads(frame[5:])
            if event["type"] == "error":
                raise RuntimeError(event["msg"])
            if event["type"] == "token" and first is None:
                first = perf_counter() - start
            if event["type"] == "done" and first is not None:
                print(f"首字 {first:.3f} 秒，完整回答 {perf_counter() - start:.3f} 秒，来源 {len(event['sources'])} 条")
                return
    raise RuntimeError("未收到完整回答")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="+", help="依次查询的问题，可传入多个")
    parser.add_argument("--runs", type=int, default=16, help="预热后采样次数，默认 16")
    parser.add_argument("--generate", action="store_true", help="额外生成一次真实回答")
    args = parser.parse_args()
    if args.runs <= 0:
        parser.error("--runs 必须为正数")
    index, mapping = load_faiss_index()
    rows, first = measure_retrieval(index, mapping, args.question[0])
    print(f"首轮检索 {first[-1]:.3f} 毫秒，取回 {rows} 条原文")
    samples = [
        measure_retrieval(index, mapping, args.question[i % len(args.question)])[1]
        for i in range(args.runs)
    ]
    print(f"{args.runs} 次检索，{len(args.question)} 个输入问题，单位毫秒")
    for stage, (median, p95) in zip(("嵌入", "FAISS", "MySQL", "检索合计"), np.percentile(samples, [50, 95], axis=0).T):
        print(f"{stage:8} P50 {median:8.3f}  P95 {p95:8.3f}")
    if args.generate:
        measure_answer(args.question[0])


if __name__ == "__main__":
    main()
