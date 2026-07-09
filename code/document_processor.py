# document_processor.py - 文档预处理：读取→拆分→加元信息→存入MySQL
import os
import time
import mysql.connector
from mysql.connector import Error
import fitz  # PyMuPDF，处理PDF
from docx import Document  # 处理Word
from config import MYSQL_CONFIG, DOC_CONFIG

# ===================== 第一步：创建MySQL表（存储文档片段） =====================
def create_doc_chunks_table():
    """创建存储文档片段的表（doc_chunks），不存在则创建"""
    try:
        # 连接MySQL
        conn = mysql.connector.connect(**MYSQL_CONFIG)
        cursor = conn.cursor()
        
        # 表结构设计：id(主键)、文档名、页码、文本内容、创建时间
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS doc_chunks (
            id INT AUTO_INCREMENT PRIMARY KEY,
            doc_name VARCHAR(255) NOT NULL COMMENT '文档名称',
            page_num INT NOT NULL COMMENT '页码（PDF有，Word为0）',
            content TEXT NOT NULL COMMENT '拆分后的文本片段',
            create_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '入库时间'
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='文档拆分片段表';
        """
        cursor.execute(create_table_sql)
        conn.commit()
        print("✅ 文档片段表 doc_chunks 创建/验证成功！")
        
    except Error as e:
        print(f"❌ 创建MySQL表失败：{e}")
        raise  # 抛出异常，终止程序（表创建失败后续无法执行）
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

# ===================== 第二步：文档拆分工具函数（核心） =====================
def split_text(text, chunk_size=DOC_CONFIG["chunk_size"], overlap=DOC_CONFIG["chunk_overlap"]):
    """
    将长文本拆分成短片段，保留重叠部分（保证上下文连贯）
    :param text: 原始长文本
    :param chunk_size: 每个片段的长度（中文字数）
    :param overlap: 相邻片段的重叠长度
    :return: 拆分后的文本片段列表
    """
    chunks = []
    start = 0
    text_length = len(text)
    
    # 循环拆分：直到处理完所有文本
    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        # 移动起始位置：前进 (chunk_size - overlap)，保留重叠
        start += (chunk_size - overlap)
    
    return chunks

# ===================== 第三步：读取PDF文档 =====================
def process_pdf(file_path):
    """读取PDF，拆分文本片段，返回「文档名+页码+片段」的列表"""
    doc_name = os.path.basename(file_path)  # 获取文档名（如 test.pdf）
    pdf_doc = fitz.open(file_path)
    chunks_with_meta = []  # 存储带元信息的片段
    
    # 遍历PDF的每一页
    for page_num, page in enumerate(pdf_doc, start=1):
        text = page.get_text().strip()  # 提取页面文本
        if not text:  # 跳过空白页
            continue
        
        # 拆分当前页的文本为短片段
        text_chunks = split_text(text)
        # 为每个片段添加元信息（文档名、页码）
        for chunk in text_chunks:
            chunks_with_meta.append({
                "doc_name": doc_name,
                "page_num": page_num,
                "content": chunk
            })
    
    pdf_doc.close()
    print(f"📄 PDF {doc_name} 处理完成：共 {len(chunks_with_meta)} 个片段")
    return chunks_with_meta

# ===================== 第四步：读取Word文档 =====================
def process_word(file_path):
    """读取Word，拆分文本片段，返回「文档名+页码(0)+片段」的列表"""
    doc_name = os.path.basename(file_path)
    word_doc = Document(file_path)
    full_text = []
    
    # 读取Word的所有段落
    for para in word_doc.paragraphs:
        para_text = para.text.strip()
        if para_text:
            full_text.append(para_text)
    full_text = "\n".join(full_text)
    
    if not full_text:  # 跳过空白Word
        print(f"📄 Word {doc_name} 无有效文本，跳过")
        return []
    
    # 拆分文本为短片段（Word无页码，page_num=0）
    text_chunks = split_text(full_text)
    chunks_with_meta = [{
        "doc_name": doc_name,
        "page_num": 0,
        "content": chunk
    } for chunk in text_chunks]
    
    print(f"📄 Word {doc_name} 处理完成：共 {len(chunks_with_meta)} 个片段")
    return chunks_with_meta

# ===================== 第五步：批量存入MySQL =====================
def insert_chunks_to_mysql(chunks_list):
    """批量将文档片段存入MySQL"""
    if not chunks_list:
        print("⚠️ 无待入库的文本片段，跳过MySQL入库")
        return
    
    try:
        conn = mysql.connector.connect(**MYSQL_CONFIG)
        cursor = conn.cursor()
        
        # 批量插入SQL（效率高于单条插入）
        insert_sql = """
        INSERT INTO doc_chunks (doc_name, page_num, content)
        VALUES (%s, %s, %s)
        """
        # 提取插入数据（元组列表，适配MySQL批量插入）
        insert_data = [(chunk["doc_name"], chunk["page_num"], chunk["content"]) 
                       for chunk in chunks_list]
        
        # 执行批量插入
        cursor.executemany(insert_sql, insert_data)
        conn.commit()
        print(f"✅ 成功入库 {cursor.rowcount} 个文档片段到MySQL！")
        
    except Error as e:
        print(f"❌ MySQL批量入库失败：{e}")
        conn.rollback()  # 插入失败回滚
        raise
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

# ===================== 主函数：整合所有流程 =====================
def main():
    """文档预处理主流程：创建表→遍历文档→处理→入库"""
    # 1. 先创建文档片段表
    create_doc_chunks_table()
    
    # 2. 获取文档目录下的所有PDF/Word文件
    doc_dir = DOC_CONFIG["doc_dir"]
    supported_extensions = (".pdf", ".docx")  # 支持的文档格式
    doc_files = [f for f in os.listdir(doc_dir) 
                 if f.lower().endswith(supported_extensions)]
    
    if not doc_files:
        print(f"⚠️ 文档目录 {doc_dir} 下无PDF/Word文件，请先放入待处理文档！")
        return
    
    # 3. 遍历处理每个文档
    all_chunks = []  # 存储所有文档的片段
    for doc_file in doc_files:
        file_path = os.path.join(doc_dir, doc_file)
        print(f"\n🔍 开始处理文档：{doc_file}")
        
        # 根据后缀调用不同的处理函数
        if doc_file.lower().endswith(".pdf"):
            chunks = process_pdf(file_path)
        elif doc_file.lower().endswith(".docx"):
            chunks = process_word(file_path)
        else:
            print(f"⚠️ 不支持的文档格式：{doc_file}，跳过")
            continue
        
        all_chunks.extend(chunks)
    
    # 4. 批量入库所有片段
    if all_chunks:
        insert_chunks_to_mysql(all_chunks)
    else:
        print("⚠️ 无有效文本片段可入库！")
    
    print("\n🎉 所有文档预处理完成！")

# ===================== 执行入口 =====================
if __name__ == "__main__":
    main()
