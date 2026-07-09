# test_config.py - 修复Ollama字段名错误，验证所有组件连接
import sys
import mysql.connector
from pymilvus import connections
import ollama

# 导入配置
from config import MYSQL_CONFIG, MILVUS_CONFIG, OLLAMA_CONFIG

# 1. 测试MySQL连接
try:
    mysql_conn = mysql.connector.connect(**MYSQL_CONFIG)
    print("✅ MySQL 连接成功！")
    mysql_conn.close()
except Exception as e:
    print(f"❌ MySQL 连接失败：{e}")
    sys.exit(1)

# 2. 测试Milvus连接
try:
    connections.connect(
        alias="default",
        host=MILVUS_CONFIG["host"],
        port=MILVUS_CONFIG["port"]
    )
    print("✅ Milvus 连接成功！")
    connections.disconnect("default")
except Exception as e:
    print(f"❌ Milvus 连接失败：{e}")
    sys.exit(1)

# 3. 测试Ollama连接（修复字段名错误：name → model）
try:
    # 先获取Ollama所有模型列表
    model_list = ollama.list()
    print(f"📌 Ollama 返回的模型列表：{model_list}")  # 打印返回结构，方便排查
    
    # 正确获取模型名：用model字段而非name
    installed_models = [m["model"] for m in model_list["models"]]
    target_model = OLLAMA_CONFIG["model_name"]
    
    if target_model in installed_models:
        print("✅ Ollama + Qwen 模型连接成功！")
        # 额外测试：调用模型生成一句话，验证可用性
        response = ollama.generate(
            model=target_model,
            prompt="你好，测试一下",
            stream=False
        )
        print(f"📝 Qwen 测试回复：{response['response']}")
    else:
        print(f"❌ Ollama 中未找到模型 {target_model}，已安装的模型：{installed_models}")
except Exception as e:
    print(f"❌ Ollama 连接失败：{e}")
    sys.exit(1)

print("\n🎉 所有组件配置验证通过！")

