# common.py —— 项目共享配置与工具函数
# 作用：把「路径配置、文本清洗、文档加载、嵌入模型加载」等可复用逻辑集中在这里，
#       供 step3~step9 各脚本调用，避免重复代码（对应档案业务里的"通用质检与著录规范"）

import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")        # 步骤2 生成的原始档案 txt
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db") # 步骤6 向量库持久化目录
MODEL_NAME = "BAAI/bge-m3"                       # 本地开源嵌入模型（多语言、中文效果好）


def clean_text(text):
    """文本清洗 —— 对应档案数字化流程中的「质检」环节。

    处理四类常见问题：
    1) 乱码：BOM(\\ufeff)、空字符(\\x00)、Unicode 替换符(\\ufffd)
    2) 换行不统一：\\r\\n / \\r 统一成 \\n
    3) 多余空行：连续 3 个以上换行压缩为 2 个
    4) 行内多余空格：连续 2 个以上空格/制表符压缩为 1 个
    """
    text = text.replace("\ufeff", "").replace("\x00", "").replace("\ufffd", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def load_and_clean():
    """加载 data/ 下全部 txt，解析「文件头(元数据) + 正文」，返回清洗后的文档列表。

    返回 list[dict]，每个元素包含：id(档案编号)、category(分类)、date(日期)、title(标题)、text(正文)
    这一步 = 档案数字化里的「著录拆解 + 质检清洗」
    """
    docs = []
    for fn in sorted(os.listdir(DATA_DIR)):
        if not fn.endswith(".txt"):
            continue
        raw = open(os.path.join(DATA_DIR, fn), encoding="utf-8").read().lstrip("\ufeff")
        # 文件头与正文用单独一行 "---" 分隔（见 step2_make_data.py）
        parts = raw.split("---\n", 1)
        header = parts[0]
        body = parts[1] if len(parts) > 1 else ""

        meta = {}
        for line in header.splitlines():
            line = line.strip()
            if "：" in line:
                k, v = line.split("：", 1)
                meta[k.strip()] = v.strip()

        docs.append({
            "id": meta.get("档案编号", fn[:-4]),
            "category": meta.get("分类", ""),
            "date": meta.get("日期", ""),
            "title": meta.get("标题", ""),
            "text": clean_text(body),
        })
    return docs


def get_embedder():
    """加载 bge-m3 嵌入模型，封装成 LangChain 兼容的 embeddings 对象。

    LangChain 的向量库只要求对象具备两个方法：
      - embed_documents(list[str]) -> list[list[float]]   （给文档向量化）
      - embed_query(str) -> list[float]                    （给提问向量化）
    这里直接用 sentence-transformers 加载本地 bge-m3，并做 L2 归一化（normalize_embeddings），
    使相似度退化为余弦相似度，检索更稳定。
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)

    class _Embedder:
        def embed_documents(self, texts):
            return model.encode(list(texts), normalize_embeddings=True).tolist()

        def embed_query(self, text):
            return model.encode(text, normalize_embeddings=True).tolist()

    return _Embedder()
