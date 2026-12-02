"""手动检查当前 RAG 使用的 MySQL 和 Ollama 配置。"""

import mysql.connector

from config import EMBEDDING_CONFIG, GENERATION_CONFIG, MYSQL_CONFIG
from rag_retriever import OLLAMA_CLIENT


def main():
    try:
        with mysql.connector.connect(**MYSQL_CONFIG):
            print("MySQL 连接成功")
    except mysql.connector.Error as error:
        print(f"MySQL 连接失败：{error}")
        return 1

    try:
        for model in (EMBEDDING_CONFIG["ollama_model"], GENERATION_CONFIG["model"]):
            OLLAMA_CLIENT.show(model)
            print(f"Ollama 模型可用：{model}")
    except Exception as error:
        print(f"Ollama 模型检查失败：{error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
