"""手动检查旧版 Milvus 服务。"""

from config import MILVUS_CONFIG


def main():
    try:
        from pymilvus import connections, utility
    except ImportError:
        print("Milvus 检查需要安装 pymilvus")
        return 1

    for host in dict.fromkeys((MILVUS_CONFIG["host"], "::1")):
        try:
            connections.connect(
                alias="default", host=host, port=MILVUS_CONFIG["port"], timeout=30
            )
        except Exception as error:
            print(f"Milvus 连接 {host} 失败：{error}")
            continue

        try:
            print(f"Milvus 已连接到 {host}，服务版本：{utility.get_server_version()}")
            return 0
        finally:
            connections.disconnect("default")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
