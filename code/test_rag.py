import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import faiss
import numpy as np
import pytest

import rag_retriever
import vector_store
from document_processor import split_text


@pytest.fixture
def vector_index():
    index = faiss.IndexFlatIP(2)
    index.add(np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32))
    return index


@pytest.fixture
def saved_index(tmp_path, monkeypatch, vector_index):
    # 发布时不跟踪用户生成的索引。用真实的旧版文件对测试进行隔离。
    index_path = tmp_path / "faiss.index"
    map_path = tmp_path / "id_map.json"
    faiss.write_index(vector_index, str(index_path))
    map_path.write_text(json.dumps({0: 47, 1: 12, 2: 9}), encoding="utf-8")
    monkeypatch.setattr(rag_retriever, "FAISS_CONFIG", {
        "index_path": str(index_path), "id_map_path": str(map_path),
    })


def test_load_existing_index_from_another_directory(tmp_path, monkeypatch, saved_index):
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)
    index, id_map = rag_retriever.load_faiss_index()
    assert index.ntotal == 3
    assert id_map == {0: 47, 1: 12, 2: 9}


def test_cli_uses_generation_model(monkeypatch):
    def generate(*, model, prompt, stream, think):
        assert model == rag_retriever.GENERATION_CONFIG["model"]
        assert think is rag_retriever.GENERATION_CONFIG["think"]
        return {"response": "回答"}

    monkeypatch.setattr(rag_retriever, "OLLAMA_CLIENT", SimpleNamespace(generate=generate), raising=False)
    assert rag_retriever.generate_answer("问题", "片段") == "回答"


def test_web_ranks_sources_and_scores_together(vector_index, monkeypatch, saved_index):
    import rag_api

    rows = [{"id": 9, "content": "末尾"}, {"id": 47, "content": "最相关"}]
    monkeypatch.setattr(rag_retriever.mysql.connector, "connect", lambda **kwargs: _connection(rows))
    monkeypatch.setattr(rag_api, "faiss_idx", vector_index)
    monkeypatch.setattr(rag_api, "id_map", {0: 47, 1: 12, 2: 9})
    monkeypatch.setattr(rag_api, "generate_query_embedding", lambda _: np.array([[1, 0]], dtype=np.float32))

    def generate(prompt, model):
        assert prompt.index("最相关") < prompt.index("末尾")
        yield {"response": "答案"}

    monkeypatch.setattr(rag_api, "ollama_generate_stream", generate)
    response = rag_api.app.test_client().post("/ask", json={"question": "召回率"})
    events = _events(response)
    assert [event["type"] for event in events] == ["status", "status", "token", "done"]
    assert events[-1]["sources"] == [rows[1], rows[0]]
    assert events[-1]["similarities"] == [1.0, 0.0]


@pytest.mark.parametrize("payload", [None, ["question"], {"question": None}, {"question": 3}, {"question": " "}])
def test_web_rejects_invalid_questions(payload, saved_index):
    from rag_api import app

    response = app.test_client().post("/ask", data=json.dumps(payload), content_type="application/json")
    assert response.status_code == 400
    assert response.json["error"]


def test_rebuilt_index_carries_its_own_database_ids(tmp_path, monkeypatch):
    paths = {
        "index_path": str(tmp_path / "faiss.index"),
        "id_map_path": str(tmp_path / "id_map.json"),
    }
    monkeypatch.setattr(vector_store, "FAISS_CONFIG", paths)
    monkeypatch.setattr(rag_retriever, "FAISS_CONFIG", paths)

    vector_store.build_faiss_index(np.array([[1, 0], [0, 1]], dtype=np.float32), [47, 9])
    assert not (tmp_path / "id_map.json").exists()
    index, id_map = rag_retriever.load_faiss_index()
    query = np.array([[1, 0]], dtype=np.float32)
    assert rag_retriever.find_similar_chunks(index, id_map, query) == [(47, 1.0), (9, 0.0)]


def test_embedding_batches_preserve_input_order(monkeypatch):
    client = MagicMock()
    client.embed.side_effect = lambda *, model, input, truncate: {
        "embeddings": [[float(text), 1.0] for text in input],
    }
    monkeypatch.setattr(vector_store.ollama, "Client", lambda **kwargs: client)

    vectors = vector_store.generate_embeddings_with_ollama_batch(["1", "2", "3"], batch_size=2)
    assert vectors.tolist() == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert [call.kwargs["input"] for call in client.embed.call_args_list] == [["1", "2"], ["3"]]
    client.embeddings.assert_not_called()


def test_simultaneous_repeated_queries_share_embedding(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from time import sleep

    calls = []

    def embed(model, prompt):
        calls.append(prompt)
        sleep(0.02)
        return {"embedding": [3, 4]}

    monkeypatch.setattr(rag_retriever, "OLLAMA_CLIENT", SimpleNamespace(embeddings=embed))
    rag_retriever._recent_embedding.cache_clear()
    start = Barrier(6)

    def query():
        start.wait()
        return rag_retriever.generate_query_embedding("同一个问题")

    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(lambda _: query(), range(6)))
    assert len(calls) == 1
    assert all(np.allclose(result, [[0.6, 0.8]]) for result in results)
    results[0][:] = 0
    assert np.allclose(results[1], [[0.6, 0.8]])
    rag_retriever._recent_embedding.cache_clear()


def test_native_idmap_fast_path_matches_faiss_for_ties_and_sparse_ids():
    index = faiss.IndexIDMap(faiss.IndexFlatIP(2))
    vectors = np.array([[1, 0], [1, 0], [-1, 0]], dtype=np.float32)
    index.add_with_ids(vectors, np.array([305, 22, 987], dtype=np.int64))
    for vector in vectors:
        query = vector.reshape(1, -1)
        scores, ids = index.search(query, 3)
        assert rag_retriever.find_similar_chunks(index, None, query, 8) == list(zip(ids[0], scores[0]))


def test_index_build_keeps_previous_file_if_later_page_fails(tmp_path, monkeypatch):
    existing = tmp_path / "faiss.index"
    existing.write_bytes(b"previous")
    monkeypatch.setattr(vector_store, "FAISS_CONFIG", {"index_path": str(existing)})
    monkeypatch.setattr(vector_store, "MYSQL_FETCH_SIZE", 2)
    monkeypatch.setitem(vector_store.EMBEDDING_CONFIG, "batch_size", 2)
    db = MagicMock()
    cursor = db.cursor.return_value
    cursor.fetchmany.side_effect = [
        [{"id": 1, "content": "a"}, {"id": 2, "content": "b"}],
        RuntimeError("page failed"),
    ]
    monkeypatch.setattr(vector_store.mysql.connector, "connect", lambda **kwargs: db)
    monkeypatch.setattr(vector_store, "_create_batch_embedder", lambda: lambda texts: np.ones((len(texts), 3)))
    with pytest.raises(RuntimeError, match="page failed"):
        vector_store.main()
    assert existing.read_bytes() == b"previous"
    assert cursor.execute.call_args.args[1] == (2, 2)
    db.close.assert_called_once()


def test_document_import_rolls_back_after_writing_the_first_batch(monkeypatch):
    import document_processor as docs

    db = MagicMock()
    monkeypatch.setattr(docs.mysql.connector, "connect", lambda **kwargs: db)
    monkeypatch.setattr(docs, "MYSQL_BATCH_ROWS", 2)

    def rows():
        yield ("file.pdf", 1, "a")
        yield ("file.pdf", 1, "b")
        raise RuntimeError("parse failed")

    with pytest.raises(RuntimeError, match="parse failed"):
        docs._insert_chunk_rows(rows())
    db.cursor.return_value.executemany.assert_called_once()
    db.rollback.assert_called_once()
    db.commit.assert_not_called()


@pytest.mark.parametrize(("length", "expected_lengths"), [(451, [451]), (500, [500]), (501, [500, 51]), (950, [500, 500])])
def test_split_text_avoids_overlap_only_chunks(length, expected_lengths):
    assert [len(chunk) for chunk in split_text("字" * length)] == expected_lengths


def _connection(rows):
    connection = MagicMock()
    connection.__enter__.return_value = connection
    cursor = connection.cursor.return_value
    cursor.__enter__.return_value = cursor
    cursor.fetchall.return_value = rows
    return connection


def _events(response):
    assert response.mimetype == "text/event-stream"
    return [json.loads(line[6:]) for line in response.get_data(as_text=True).splitlines() if line.startswith("data: ")]
