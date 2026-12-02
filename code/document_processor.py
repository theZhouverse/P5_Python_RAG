# document_processor.py - 文档预处理：读取→拆分→加元信息→存入MySQL
import os
from contextlib import closing, contextmanager, suppress
from itertools import chain, islice
import mysql.connector
from mysql.connector import Error
import fitz  # PyMuPDF，处理PDF
from docx import Document  # 处理Word
from config import MYSQL_CONFIG, DOC_CONFIG


MYSQL_BATCH_ROWS = 512


@contextmanager
def _mysql_transaction():
    conn = mysql.connector.connect(**MYSQL_CONFIG)
    cursor = None
    try:
        cursor = conn.cursor()
        yield cursor
        conn.commit()
    except BaseException:
        # 连接中断时回滚也可能失败，保留原始异常。
        with suppress(Error):
            conn.rollback()
        raise
    finally:
        if cursor is not None:
            with suppress(Error):
                cursor.close()
        with suppress(Error):
            conn.close()


# ===================== 第一步：创建MySQL表（存储文档片段） =====================
def create_doc_chunks_table():
    """创建存储文档片段的表（doc_chunks），不存在则创建"""
    try:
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
        with _mysql_transaction() as cursor:
            cursor.execute(create_table_sql)
        print("✅ 文档片段表 doc_chunks 创建/验证成功！")
        
    except Error as e:
        print(f"❌ 创建MySQL表失败：{e}")
        raise  # 抛出异常，终止程序（表创建失败后续无法执行）

# ===================== 第二步：文档拆分工具函数（核心） =====================
def _iter_text_chunks(text, chunk_size=DOC_CONFIG["chunk_size"], overlap=DOC_CONFIG["chunk_overlap"]):
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size 必须大于 0，且 0 <= overlap < chunk_size")

    text_length = len(text)
    for start in range(0, text_length, chunk_size - overlap):
        end = start + chunk_size
        yield text[start:end]
        if end >= text_length:
            break


def split_text(text, chunk_size=DOC_CONFIG["chunk_size"], overlap=DOC_CONFIG["chunk_overlap"]):
    """按字符数拆分文本，返回包含相邻重叠内容的片段列表。"""
    return list(_iter_text_chunks(text, chunk_size, overlap))


def _chunk_dicts(rows):
    return [
        {"doc_name": doc_name, "page_num": page_num, "content": content}
        for doc_name, page_num, content in rows
    ]

# ===================== 第三步：读取PDF文档 =====================
def _iter_pdf_rows(file_path):
    doc_name = os.path.basename(file_path)
    chunk_count = 0
    with fitz.open(file_path) as pdf_doc:
        for page_num, page in enumerate(pdf_doc, start=1):
            text = page.get_text().strip()
            for chunk in _iter_text_chunks(text):
                chunk_count += 1
                yield doc_name, page_num, chunk
    print(f"📄 PDF {doc_name} 处理完成：共 {chunk_count} 个片段")


def process_pdf(file_path):
    """读取 PDF，返回包含文档名、页码和文本的片段列表。"""
    return _chunk_dicts(_iter_pdf_rows(file_path))

# ===================== 第四步：读取Word文档 =====================
def _iter_word_rows(file_path):
    doc_name = os.path.basename(file_path)
    paragraphs = (paragraph.text.strip() for paragraph in Document(file_path).paragraphs)
    full_text = "\n".join(filter(None, paragraphs))
    if not full_text:
        print(f"📄 Word {doc_name} 无有效文本，跳过")
        return

    chunk_count = 0
    for chunk in _iter_text_chunks(full_text):
        chunk_count += 1
        yield doc_name, 0, chunk
    print(f"📄 Word {doc_name} 处理完成：共 {chunk_count} 个片段")


def process_word(file_path):
    """读取 Word，返回包含文档名、页码 0 和文本的片段列表。"""
    return _chunk_dicts(_iter_word_rows(file_path))

# ===================== 第五步：批量存入MySQL =====================
def _insert_chunk_rows(rows, *, create_table=False):
    batch = list(islice(rows, MYSQL_BATCH_ROWS))
    if not batch:
        return None
    if create_table:
        create_doc_chunks_table()

    insert_sql = """
    INSERT INTO doc_chunks (doc_name, page_num, content)
    VALUES (%s, %s, %s)
    """
    inserted_count = 0
    try:
        with _mysql_transaction() as cursor:
            while batch:
                cursor.executemany(insert_sql, batch)
                inserted_count += cursor.rowcount
                batch = list(islice(rows, MYSQL_BATCH_ROWS))
    except Error as e:
        print(f"❌ MySQL批量入库失败：{e}")
        raise

    print(f"✅ 成功入库 {inserted_count} 个文档片段到MySQL！")
    return inserted_count


def insert_chunks_to_mysql(chunks_list):
    """按固定批次将文档片段存入同一事务。"""
    rows = ((chunk["doc_name"], chunk["page_num"], chunk["content"]) for chunk in chunks_list or ())
    if _insert_chunk_rows(rows) is None:
        print("⚠️ 无待入库的文本片段，跳过MySQL入库")


def _iter_document_rows(doc_files):
    for doc_file in doc_files:
        print(f"\n🔍 开始处理文档：{doc_file.name}")
        if doc_file.name.lower().endswith(".pdf"):
            yield from _iter_pdf_rows(doc_file.path)
        else:
            yield from _iter_word_rows(doc_file.path)

# ===================== 主函数：整合所有流程 =====================
def main():
    """逐文档读取并拆分，分批写入 MySQL 后一次提交。"""
    doc_dir = DOC_CONFIG["doc_dir"]
    supported_extensions = (".pdf", ".docx")
    with os.scandir(doc_dir) as entries:
        doc_files = (
            entry for entry in entries
            if entry.name.lower().endswith(supported_extensions) and entry.is_file()
        )
        first_file = next(doc_files, None)
        if first_file is None:
            print(f"⚠️ 文档目录 {doc_dir} 下无PDF/Word文件，请先放入待处理文档！")
            return

        with closing(_iter_document_rows(chain((first_file,), doc_files))) as rows:
            inserted_count = _insert_chunk_rows(rows, create_table=True)

    if inserted_count is None:
        print("⚠️ 无有效文本片段可入库！")

    print("\n🎉 所有文档预处理完成！")

# ===================== 执行入口 =====================
if __name__ == "__main__":
    main()
