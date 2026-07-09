# test_milvus.py - 验证127.0.0.1:19530连接Milvus
from pymilvus import connections, utility
from config import MILVUS_CONFIG

try:
    # 强制连接127.0.0.1:19530
    connections.connect(
        alias="default",
        host=MILVUS_CONFIG["host"],
        port=MILVUS_CONFIG["port"],
        timeout=30  # 延长超时时间，避免连接慢
    )
    print(f"✅ 成功连接Milvus！地址：{MILVUS_CONFIG['host']}:{MILVUS_CONFIG['port']}")
    print(f"📌 Milvus服务状态：{utility.get_server_version()}")
    connections.disconnect("default")
except Exception as e:
    print(f"❌ Milvus连接失败：{e}")
    # 备用方案：尝试用::1（tcp6的本地地址）
    try:
        connections.connect(alias="default", host="::1", port=19530)
        print("✅ 用tcp6地址::1连接Milvus成功！")
        connections.disconnect("default")
    except:
        print("❌ 所有地址都无法连接，请检查Milvus服务！")
