# test_clip.py
import torch
from PIL import Image
import clip
from pathlib import Path

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model, preprocess = clip.load("ViT-B/32", device=device)

# 测试图片路径（根据你的实际路径调整）
image_paths = [
    "data/images/beach_sunset.jpg",
    "data/images/city_night.jpg",
    "data/images/snowy_mountain.jpg"
]

images = []
for img_path in image_paths:
    try:
        image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
        images.append(image)
    except Exception as e:
        print(f"⚠️ 加载失败: {img_path}, {e}")

image_input = torch.cat(images, dim=0)

# 文本描述
text_descriptions = [
    "a photo of a sunset on the beach",
    "a city skyline at night with lights",
    "a snowy mountain landscape"
]

text_input = clip.tokenize(text_descriptions).to(device)

# 推理
with torch.no_grad():
    image_features = model.encode_image(image_input)
    text_features = model.encode_text(text_input)
    logits_per_image, logits_per_text = model(image_input, text_input)
    probs = logits_per_image.softmax(dim=-1).cpu().numpy()

print("\n📊 图文匹配概率:")
for i, img_path in enumerate(image_paths):
    print(f"{Path(img_path).name}:")
    for j, txt in enumerate(text_descriptions):
        print(f"  {txt} → {probs[i][j]:.3f}")
