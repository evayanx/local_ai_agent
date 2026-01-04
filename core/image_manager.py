# core/image_manager.py
import torch
from pathlib import Path
from typing import List

from core.vector_db import get_chroma_collection
from core.multimodal_model import MultimodalEmbedder
from utils.file_utils import list_images_in_dir
from utils.logger import log
import warnings
warnings.filterwarnings("ignore", module="transformers")



embedder = MultimodalEmbedder()
# 使用不同的集合避免冲突！
image_collection = get_chroma_collection("images")  # 独立集合


def index_images(image_folder: str = "data/Images"):
    """索引所有图片到向量库"""
    image_paths = list_images_in_dir(image_folder)
    if not image_paths:
        print(f"未在 {image_folder} 中发现图片")
        return

    # 获取已存在的 ID
    existing = image_collection.get()
    existing_ids = set(existing["ids"]) if existing["ids"] else set()

    new_paths = [p for p in image_paths if Path(p).name not in existing_ids]
    if not new_paths:
        print("所有图像已完成索引")
        return

    print(f"正在索引 {len(new_paths)} 张新图像...")
    embeddings = embedder.encode_image([str(p) for p in new_paths])

    image_collection.upsert(
        ids=[Path(p).name for p in new_paths],
        embeddings=embeddings,
        metadatas=[{"filepath": str(p)} for p in new_paths]
    )
    print(f"成功索引 {len(embeddings)} 张图像")


def search_image(query: str, n_results: int = 5):
    """以文搜图：根据自然语言描述查找最匹配图像"""
    # 编码文本查询（使用 CLIP 的 text encoder）
    inputs = embedder.clip_processor(text=[query], return_tensors="pt", padding=True)
    inputs = {k: v.to(embedder.device) for k, v in inputs.items()}
    with torch.no_grad():
        text_emb = embedder.clip_model.get_text_features(**inputs)
    query_embedding = text_emb.cpu().numpy().tolist()

    results = image_collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["metadatas", "distances"]
    )

    print(f"\n搜索图像: '{query}'")
    for i in range(len(results["ids"][0])):
        img_id = results["ids"][0][i]
        distance = results["distances"][0][i]
        similarity = 1 - float(distance)
        metadata = results["metadatas"][0][i]
        print(f"1. [{similarity:.3f}] {img_id} → {metadata['filepath']}")
