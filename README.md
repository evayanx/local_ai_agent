# Local Multimodal AI Agent  
> 本地多模态智能文献与图像管理助手

一个基于 Python 的本地化 AI 助手，帮助你用自然语言智能管理学术论文和图像素材。无需联网、不依赖云端 API，保护隐私的同时实现语义搜索、自动分类与图文检索。

## 项目简介

在科研学习过程中，我们常常积累大量 PDF 论文和图像资料，但传统的按文件名查找方式效率低下。本项目是一个 **本地部署的多模态 AI 智能助手**，利用 Sentence-BERT、CLIP 等轻量级模型，实现：

- 使用自然语言提问即可找到相关论文
- 添加新论文时自动识别领域并归类
- 批量整理混乱文件夹
- 输入文字描述即可查找最匹配的图片


## 核心功能

### 1. 智能文献管理
| 功能 | 说明 |
|------|------|
| **语义搜索** | 支持使用自然语言提问（如“Transformer 的核心架构是什么？”），系统基于语义理解返回最相关的论文文件及具体页码 |
| **自动分类** | 添加新论文时，根据指定主题（如 `"CV, NLP, RL"`）自动分析内容，将其归类并移动到对应的子文件夹中 |
| **批量整理** | 支持对现有的混乱文件夹进行“一键整理”，自动扫描所有 PDF 并归档 |
| **文件索引** | 仅返回相关文件列表，方便快速定位所需文献 |

### 2. 智能图像管理
| 功能 | 说明 |
|------|------|
| **以文搜图** | 利用多模态图文匹配技术，支持通过自然语言描述（如“海边的日落”）来查找本地图片库中最匹配的图像 |


## 环境要求与依赖安装

### 系统环境
- **操作系统**: Windows 
- **Python 版本**: 3.10
- **内存建议**: 8GB 及以上

### 安装步骤

1. 克隆或下载项目：
   ```bash
   git clone https://github.com/evayanx/local_ai_agent.git
   cd local_ai_agent

2. 创建虚拟环境并安装依赖：
   python -m venv venv
   venv\Scripts\activate

   pip install -r requirements.txt

3. 目录结构说明：
local_ai_agent/
├── main.py                  # 主程序入口
├── README.md                # 当前文档
├── requirements.txt         # 所有依赖包
│
├── core/                    # 核心逻辑模块
│   ├── paper_manager.py     # 论文管理：分类、搜索、整理
│   ├── image_manager.py     # 图像管理：以文搜图
│   ├── vector_db.py         # 向量数据库封装
│   └── multimodal_model.py  # 多模态模型抽象层
│
├── utils/                   # 工具函数
│   ├── file_utils.py        # 文件操作
│   └── logger.py             # 日志记录
│
├── data/                    # 数据存储目录
│   ├── Papers/              # 存放分类后的论文
│   ├── Images/              # 图片素材库
│   └── chroma_db/           # Chroma 向量数据库
│
├── test_papers/             # 测试用论文 PDF
├── unsorted_papers/         # 待整理的混乱论文


## 技术栈

| 模块 | 技术 |
|------|------|
| 文本嵌入 | `all-MiniLM-L6-v2` (SentenceTransformers) |
| 图像理解 | `CLIP-ViT-B/32` (OpenAI) |
| 向量数据库 | `ChromaDB` |
| PDF 解析 | `PyMuPDF` |
| 架构设计 | 模块化开发（core/utils） |

## 项目使用说明

项目根目录下提供统一入口 main.py，支持以下命令调用核心功能：
```bash
# 添加并分类单篇论文
python main.py add_paper test_papers/xxx.pdf --topics "CV,NLP,RL"

# 输出示例
第 1 页: 提取到 2857 字符文本
第 2 页: 提取到 4255 字符文本
...
分类结果: 'NLP' (得分: 0.598)
已移动: data\Papers\NLP\...
[成功] 已归类到: NLP -> data\Papers\NLP\...


# 批量整理混乱文件夹
python main.py organize_papers unsorted_papers --topics "CV,NLP,RL"
系统会自动识别每篇论文所属领域，并分别归档至 data/Papers/CV、NLP 或 RL 目录。

# 语义搜索论文
使用自然语言提问，系统基于语义理解返回最相关的论文。
python main.py search_paper "如何用神经网络玩Atari游戏？"

#输出示例
语义搜索结果:
1. [0.131] dqn_nature.pdf (页码: 9)
1. [0.124] bert.pdf (页码: 15)
1. [0.117] attention_is_all_you_need.pdf (页码: 1)


# 以文搜图
输入文字描述，在本地图片库中查找最匹配的图像。
python main.py search_image "海边的日落"

# 输出示例
搜索图像: 'a sunset on the beach'
1. [0.281] beach_sunset.jpg → data\Images\beach_sunset.jpg
1. [0.164] city_night.jpg → data\Images\city_night.jpg
1. [0.128] snowy_mountain.jpg → data\Images\snowy_mountain.jpg
1. [0.123] study_desk.jpg → data\Images\study_desk.jpg


