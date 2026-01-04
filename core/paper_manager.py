# core/paper_manager.py
"""
论文管理核心模块：支持添加、分类、搜索与批量整理
"""
import os
from pathlib import Path
from typing import List, Dict
import numpy as np
from sklearn.preprocessing import normalize
import logging

# 初始化日志
log = logging.getLogger("paper_manager")
if not log.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s %(levelname)s: %(message)s')
    handler.setFormatter(formatter)
    log.addHandler(handler)
    log.setLevel(logging.INFO)

# 导入工具函数（请确保 utils/file_utils.py 存在）
from utils.file_utils import extract_text_from_pdf_by_page
from core.vector_db import get_chroma_collection
from core.multimodal_model import MultimodalEmbedder


# 全局模型和数据库
embedder = MultimodalEmbedder()
papers_collection = get_chroma_collection("papers")

# 主题原型描述（用于分类）
TOPIC_PROTOTYPES = {
    "CV": (
        "This paper focuses on computer vision tasks such as object detection, "
        "image segmentation, CNN architectures, or visual recognition using deep learning."
    ),
    "NLP": (
        "This paper discusses natural language processing methods including transformers, "
        "language modeling, machine translation, BERT, attention mechanisms, or text generation."
    ),
    "RL": (
        "This paper presents reinforcement learning algorithms such as Q-learning, "
        "policy gradients, DQN, PPO, or applies them to control problems and games."
    )
}


def add_paper(pdf_path: str, topics: List[str]):
    """
    添加单篇论文：提取 → 分类 → 移动 → 存入向量库
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")

    log.info(f"开始处理论文: {pdf_path.name}")

    # 1. 提取每页文本
    pages = extract_text_from_pdf_by_page(str(pdf_path))
    for i, (text, page_num) in enumerate(pages):
        char_count = len(text.strip())
        if char_count > 0:
            print(f"第 {page_num} 页: 提取到 {char_count} 字符文本")

    # 2. 切分为文本块
    chunks = []
    for text, page_num in pages:
        cleaned = text.strip()
        if len(cleaned) < 50:
            continue
        sentences = cleaned.split('. ')
        chunk_text = ""
        for sent in sentences:
            temp = chunk_text + sent + ". "
            if len(temp) < 512:
                chunk_text = temp
            else:
                if len(chunk_text) > 100:
                    chunks.append({"text": chunk_text.strip(), "page": page_num})
                chunk_text = sent + ". "
        if len(chunk_text) > 100:
            chunks.append({"text": chunk_text.strip(), "page": page_num})

    if not chunks:
        log.warning(f"未能从 {pdf_path.name} 中提取有效内容")
        return

    # 3. 分类
    doc_texts = [c["text"] for c in chunks]
    doc_embeddings = embedder.text_model.encode(doc_texts)
    doc_embedding = np.mean(doc_embeddings, axis=0).reshape(1, -1)
    doc_embedding = normalize(doc_embedding, norm='l2')

    valid_topics = [t for t in topics if t in TOPIC_PROTOTYPES]
    prototype_texts = [TOPIC_PROTOTYPES[t] for t in valid_topics]
    proto_embeddings = embedder.text_model.encode(prototype_texts)
    proto_embeddings = normalize(proto_embeddings, norm='l2')

    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity(doc_embedding, proto_embeddings)[0]
    best_idx = int(np.argmax(similarities))
    category = valid_topics[best_idx]
    score = float(similarities[best_idx])
    print(f"分类结果: '{category}' (得分: {score:.3f})")

    # 4. 移动文件
    dest_dir = Path("data/Papers") / category
    dest_dir.mkdir(parents=True, exist_ok=True)
    new_path = dest_dir / pdf_path.name

    try:
        if new_path.exists():
            log.warning(f"目标文件已存在，跳过移动: {new_path}")
        else:
            pdf_path.rename(new_path)
        print(f"已移动: {pdf_path} → {new_path}")
    except Exception as e:
        log.error(f"移动文件失败: {e}")
        raise

    # 5. 存入向量数据库
    ids = []
    documents = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        _id = f"{pdf_path.stem}_chunk_{i}"
        ids.append(_id)
        documents.append(chunk["text"])
        metadatas.append({
            "filename": pdf_path.name,
            "page": chunk["page"],
            "category": category,
            "source": str(new_path)
        })

    embeddings_raw = embedder.text_model.encode(documents)
    embeddings = normalize(embeddings_raw, norm='l2').tolist()

    papers_collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )
    print(f"已将文档 '{pdf_path.name}' 的 {len(chunks)} 个文本块存入向量库")
    print(f"[成功] 已归类到: {category} -> {new_path}")


def batch_organize(folder: str, topics: List[str]):
    """
    批量整理混乱文件夹中的所有 PDF
    """
    folder_path = Path(folder)
    if not folder_path.exists():
        print(f"错误：文件夹不存在 → {folder_path}")
        return
    if not folder_path.is_dir():
        print(f"错误：这不是一个文件夹 → {folder_path}")
        return

    pdf_files = list(folder_path.glob("*.pdf"))
    if len(pdf_files) == 0:
        print(f"在 {folder_path} 中没有发现任何 PDF 文件")
        return

    print(f"开始批量整理 {len(pdf_files)} 个文件...")
    success_count = 0

    for pdf_file in pdf_files:
        try:
            add_paper(str(pdf_file), topics)
            success_count += 1
        except Exception as e:
            print(f"[失败] 处理 {pdf_file.name} 时出错：{e}")

    print(f"批量整理完成！成功处理 {success_count}/{len(pdf_files)} 个文件")


def search_papers(query: str, n_results: int = 5):
    """
    语义搜索论文
    """
    query_embedding_raw = embedder.text_model.encode([query])
    query_embedding = normalize(query_embedding_raw, norm='l2').tolist()

    results = papers_collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["metadatas", "distances", "documents"]
    )

    print("\n语义搜索结果:")
    seen_files = set()
    matches = []

    for i in range(len(results["ids"][0])):
        meta = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        similarity = 1.0 - float(distance)
        filename = meta["filename"]

        if filename not in seen_files:
            seen_files.add(filename)
            matches.append((similarity, meta))

    matches.sort(key=lambda x: x[0], reverse=True)

    for sim, meta in matches:
        print(f"1. [{sim:.3f}] {meta['filename']} (页码: {meta['page']})")
