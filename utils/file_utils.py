# utils/file_utils.py
import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Tuple

def extract_text_from_pdf_by_page(pdf_path: str) -> List[Tuple[str, int]]:
    """从 PDF 提取每页文本"""
    doc = fitz.open(pdf_path)
    pages = []
    for i in range(doc.page_count):
        page = doc.load_page(i)
        text = page.get_text("text").strip()
        if len(text) > 0:
            pages.append((text, i + 1))  # (text, page_num)
    doc.close()
    return pages

def list_images_in_dir(folder: str, extensions=None):
    """列出指定目录下的所有图片文件"""
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    folder = Path(folder)
    files = []
    for ext in extensions:
        files.extend(folder.glob(f"*{ext}"))
    return sorted(files)
