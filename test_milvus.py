from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility

# 1. 连接Milvus
connections.connect("default", host="127.0.0.1", port="19530")

# 2. 创建测试集合（向量维度768，适配主流embedding模型）
fields = [
    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
    FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=512),
    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=768)
]
schema = CollectionSchema(fields, "测试RAG的向量集合")
collection = Collection("rag_test", schema)

# 3. 验证（输出"Milvus连接成功！"即正常）
print("Milvus连接成功！")
print("当前集合列表：", utility.list_collections())

# 清理测试数据（可选）
utility.drop_collection("rag_test")
connections.disconnect("default")
