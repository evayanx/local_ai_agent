# core/vector_db.py
"""
向量数据库管理模块
使用 ChromaDB 持久化存储文本/图像 embedding，并指定余弦相似度度量
"""
import chromadb
from chromadb.config import Settings
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", module="transformers")


def get_chroma_collection(name: str, db_path: str = "data/chroma_db"):
    """
    获取或创建一个使用余弦相似度的持久化集合
    :param name: 集合名称，如 "papers", "images"
    :param db_path: 数据库存储路径
    :return: Chroma collection 对象
    """
    # 确保目录存在
    Path(db_path).mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=db_path)

    # 创建集合时显式指定使用 cosine 距离
    collection = client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
    )
    return collection
