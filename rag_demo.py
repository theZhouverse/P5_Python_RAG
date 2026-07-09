# 基础文档加载与分割相关导入（无需修改）
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# 向量嵌入与Milvus向量库相关导入（无需修改）
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Milvus
# 【关键修改1】langchain 1.x中PromptTemplate移至langchain_core.prompts
from langchain_core.prompts import PromptTemplate
# 可选：OpenAI LLM导入（代码中实际用的是Ollama，保留仅作兼容）
from langchain_openai import ChatOpenAI
# 【关键修改2】langchain 1.x中RetrievalQA需从子模块精准导入
from langchain.chains.retrieval_qa import RetrievalQA

# --------------------------
# 第一步：加载并分割PDF文档
# --------------------------
def load_and_split_doc(pdf_path):
    """
    加载PDF文件并分割为固定长度的文本片段
    :param pdf_path: PDF文件的本地路径
    :return: 分割后的文档片段列表
    """
    # 初始化PDF加载器
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    
    # 文本分割器（适配中文的分割规则）
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,               # 每个文本片段的字符数
        chunk_overlap=50,             # 片段间重叠字符数（保证上下文连贯）
        separators=["\n\n", "\n", "。", "！", "？", "，", "、"]  # 中文优先分割符
    )
    split_docs = text_splitter.split_documents(docs)
    print(f"✅ 文档分割完成，共生成 {len(split_docs)} 个文本片段")
    return split_docs

# --------------------------
# 第二步：将文本片段向量化并入库Milvus
# --------------------------
def init_milvus_vector_db(docs):
    """
    将分割后的文档片段转换为向量，存入Milvus向量库
    :param docs: 分割后的文档片段列表
    :return: Milvus向量库实例
    """
    # 初始化开源嵌入模型（轻量、免费、适配中文）
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # 连接Milvus并写入向量数据
    vector_db = Milvus.from_documents(
        documents=docs,
        embedding=embeddings,
        connection_args={
            "host": "127.0.0.1",  # Milvus本地服务地址
            "port": "19530"       # Milvus默认端口
        },
        collection_name="rag_demo_collection"  # 向量库集合名（可自定义）
    )
    print("✅ 向量数据已成功入库Milvus！")
    return vector_db

# --------------------------
# 第三步：构建RAG检索问答链（对接本地Ollama+Qwen模型）
# --------------------------
def rag_qa_chain(vector_db):
    """
    构建检索增强问答链，结合向量检索和本地LLM
    :param vector_db: Milvus向量库实例
    :return: 可调用的问答链实例
    """
    # 导入Ollama对接模块（延迟导入减少初始化耗时）
    from langchain_ollama import ChatOllama
    
    # 初始化本地LLM（Qwen-7B模型）
    llm = ChatOllama(
        model="qwen:7B-q4_0",    # 本地Ollama已拉取的模型名（需与本地一致）
        temperature=0.1,         # 回答随机性（0-1，越低越严谨）
        base_url="http://localhost:11434"  # Ollama默认服务地址
    )
    
    # 自定义提示词模板（引导LLM基于检索结果回答）
    prompt_template = """
请严格基于以下检索到的上下文信息回答问题，禁止编造上下文外的内容：
{context}

用户问题：{question}

回答要求：
1. 语言简洁、逻辑清晰；
2. 仅使用上文提供的信息；
3. 若上下文无相关信息，直接回复“未检索到相关内容”。

最终回答：
    """
    # 初始化提示词模板
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]  # 模板中需要替换的变量
    )
    
    # 构建检索问答链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # 将所有检索结果拼接后传入LLM
        retriever=vector_db.as_retriever(search_kwargs={"k": 3}),  # 检索Top3相关片段
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True  # 返回检索到的原文片段（便于溯源）
    )
    return qa_chain

# --------------------------
# 主函数：启动RAG问答系统
# --------------------------
if __name__ == "__main__":
    # **************************
    # 请替换为你的本地PDF文件路径
    # **************************
    PDF_PATH = "test_docs.pdf"
    
    try:
        # 1. 加载并分割文档
        docs = load_and_split_doc(PDF_PATH)
        
        # 2. 初始化Milvus向量库
        vector_db = init_milvus_vector_db(docs)
        
        # 3. 构建问答链
        qa_chain = rag_qa_chain(vector_db)
        
        # 4. 交互式问答循环
        print("\n===== 🚀 RAG问答系统已启动（输入exit退出）=====")
        while True:
            question = input("\n请输入你的问题：")
            if question.lower() == "exit":
                print("👋 问答系统已退出！")
                break
            # 调用问答链获取结果
            result = qa_chain.invoke({"query": question})
            # 输出回答
            print("\n💡 回答：", result["result"])
            # 输出参考的文档片段
            print("\n📚 参考文档片段：")
            for i, doc in enumerate(result["source_documents"]):
                print(f"{i+1}. {doc.page_content[:200]}...")
    
    except FileNotFoundError:
        print(f"❌ 错误：未找到PDF文件，请检查路径是否正确：{PDF_PATH}")
    except ConnectionRefusedError:
        print("❌ 错误：无法连接Milvus/Ollama服务，请确认服务已启动！")
    except Exception as e:
        print(f"❌ 运行出错：{str(e)}")

