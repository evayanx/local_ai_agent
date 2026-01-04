# main.py
"""
本地多模态 AI 助手入口文件
支持命令行调用：
- add_paper
- organize_papers
- search_paper
- search_image
"""

import click

# 延迟导入，在命令执行时才导入，避免启动报错
from core.paper_manager import add_paper as pm_add_paper
from core.paper_manager import batch_organize as pm_batch_organize
from core.paper_manager import search_papers as pm_search_papers
from core.image_manager import index_images as im_index_images
from core.image_manager import search_image as im_search_image
import warnings
warnings.filterwarnings("ignore", module="transformers")


@click.group()
def cli():
    """本地 AI 智能文献与图像管理助手"""
    pass


@cli.command(name="add_paper")
@click.argument("pdf_path", type=click.Path(exists=True))
@click.option("--topics", default="CV,NLP,RL", help='主题列表，如 "CV,NLP,RL"')
def add_paper_cmd(pdf_path, topics):
    """添加单篇论文并自动分类归档"""
    topic_list = [t.strip() for t in topics.split(",") if t.strip()]
    try:
        pm_add_paper(pdf_path, topic_list)
    except Exception as e:
        click.echo(f"处理失败: {e}")


@cli.command(name="organize_papers")
@click.argument("folder", type=click.Path(exists=True))
@click.option("--topics", default="CV,NLP,RL", help='主题列表')
def organize_papers_cmd(folder, topics):
    """批量整理混乱文件夹中的所有 PDF 论文"""
    topic_list = [t.strip() for t in topics.split(",") if t.strip()]
    try:
        pm_batch_organize(folder, topic_list)
    except Exception as e:
        click.echo(f"批量整理失败: {e}")


@cli.command(name="search_paper")
@click.argument("query", type=str)
def search_paper_cmd(query):
    """语义搜索论文：输入自然语言问题查找最相关论文"""
    try:
        pm_search_papers(query)
    except Exception as e:
        click.echo(f"搜索失败: {e}")


@cli.command(name="search_image")
@click.argument("query", type=str)
def search_image_cmd(query):
    """以文搜图：根据文字描述查找最匹配的本地图片"""
    try:
        im_index_images()
        im_search_image(query)
    except Exception as e:
        click.echo(f"图像搜索失败: {e}")


if __name__ == "__main__":
    cli()
