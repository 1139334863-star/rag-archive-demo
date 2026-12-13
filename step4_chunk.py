# step4_chunk.py —— 步骤4：两种切分方案（本项目核心对比实验，对应档案「分卷/目录」环节）
# 方案① 固定字符长度：RecursiveCharacterTextSplitter —— 按字符数机械切分，块间有重叠
# 方案② 语义切分：SemanticChunker —— 借助 bge-m3 向量判断语义转折点，在语义边界处断开
#
# 为什么要对比：档案正文若机械切分，可能把同一件事拆成两半、或把两件事塞进一块，
# 导致检索召回"答非所问"。语义切分尝试按主题分块，理论上召回更准。步骤9 会量化对比。

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker

from common import load_and_clean, get_embedder

# 说明：Demo 素材较短，故意用小 chunk_size 让"切分"能真正发生；
# 真实档案正文（几百~几千字）应改用 300~500 的 chunk_size。
CHUNK_SIZE = 80
CHUNK_OVERLAP = 20


def _wrap(doc, piece, idx, scheme):
    """把一块文本 + 档案元数据打包，后续入库时元数据用于过滤检索（如按分类/日期）"""
    piece = piece.strip().lstrip("。，、；：！？")  # 规整：去掉固定切分可能残留的句首标点
    return {
        "text": piece,
        "id": doc["id"],
        "category": doc["category"],
        "date": doc["date"],
        "title": doc["title"],
        "chunk_index": idx,
        "scheme": scheme,
    }


def fixed_chunks(docs):
    """方案①：固定长度切分。优先在句末标点/换行处断，尽量不把句子从中间切断。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = []
    for d in docs:
        for i, piece in enumerate(splitter.split_text(d["text"])):
            chunks.append(_wrap(d, piece, i, "fixed"))
    return chunks


def semantic_chunks(docs, embedder):
    """方案②：语义切分。先按句切，再用 bge-m3 计算相邻句相似度，在相似度陡降处断块。"""
    splitter = SemanticChunker(
        embedder,
        # 阈值：相邻句距离超过整体 70 分位就断句。默认 95 太保守，中文短文本主题边界浅，切不开
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=70,
        # 关键：默认切句正则只认英文标点 [.?!]，中文文本必须显式加上中文标点，否则整篇被当成一句
        sentence_split_regex=r"(?<=[.?!。？！；])\s*",
    )
    chunks = []
    for d in docs:
        # 过滤切分可能产生的空块/纯空白块
        pieces = [p.strip() for p in splitter.split_text(d["text"]) if p.strip()]
        for i, piece in enumerate(pieces):
            chunks.append(_wrap(d, piece, i, "semantic"))
    return chunks


if __name__ == "__main__":
    docs = load_and_clean()
    emb = get_embedder()  # 语义切分需要嵌入模型

    fixed = fixed_chunks(docs)
    sem = semantic_chunks(docs, emb)

    print(f"方案① 固定切分：共 {len(fixed)} 块")
    print(f"方案② 语义切分：共 {len(sem)} 块\n")

    # 对比展示同一份多主题档案（会议纪要）在两种方案下的切分结果
    print("=== 对比：DA-2023-HY-008（多主题会议纪要）===")
    print("--- 固定切分 ---")
    for c in fixed:
        if c["id"] == "DA-2023-HY-008":
            print(f"[{c['chunk_index']}] {c['text']}")
    print("--- 语义切分 ---")
    for c in sem:
        if c["id"] == "DA-2023-HY-008":
            print(f"[{c['chunk_index']}] {c['text']}")
