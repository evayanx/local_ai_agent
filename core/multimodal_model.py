# core/multimodal_model.py
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
import torch
import warnings
warnings.filterwarnings("ignore", module="transformers")


class MultimodalEmbedder:
    def __init__(self):
        # 文本编码器（轻量级）
        self.text_model = SentenceTransformer("all-MiniLM-L6-v2")  # 输出 384 维

        # 图像编码器（CLIP ViT-B/32）
        self.clip_model_name = "openai/clip-vit-base-patch32"  # 输出 512 维
        self.clip_model = CLIPModel.from_pretrained(self.clip_model_name)
        self.clip_processor = CLIPProcessor.from_pretrained(self.clip_model_name)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_model.to(self.device)

    def encode_text(self, texts: list) -> list:
        """编码文本为向量（384维）"""
        return self.text_model.encode(texts).tolist()

    def encode_image(self, image_paths: list) -> list:
        """编码图像为向量（512维）"""
        embeddings = []
        for img_path in image_paths:
            try:
                inputs = self.clip_processor(images=[img_path], return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    img_emb = self.clip_model.get_image_features(**inputs)
                embeddings.append(img_emb.squeeze().cpu().numpy().tolist())
            except Exception as e:
                print(f"[警告] 图像处理失败 {img_path}: {e}")
                continue
        return embeddings
