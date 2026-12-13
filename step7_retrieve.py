# step7_retrieve.py —— 步骤7：检索函数（向量召回 + 元数据过滤，对应档案「检索调档」）
# 核心：query 文本 -> bge-m3 向量 -> 在集合里找最相近的块，可叠加元数据过滤（如只看某分类/日期）

import chromadb

from common import CHROMA_DIR, get_embedder


def retrieve(collection, query, embedder, k=3, category=None):
    """向量召回 + 可选元数据过滤，返回召回片段列表。

    collection: chromadb 集合对象
    query: 用户问句
    k: 召回条数
    category: 若指定，则只在该分类下召回（演示「按档案分类调档」）
    """
    qv = embedder.embed_query(query)
    where = {"category": category} if category else None
    res = collection.query(
        query_embeddings=[qv],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for i in range(len(res["ids"][0])):
        hits.append({
            "doc": res["documents"][0][i],
            "archive_id": res["metadatas"][0][i]["archive_id"],
            "category": res["metadatas"][0][i]["category"],
            "title": res["metadatas"][0][i]["title"],
            "distance": res["distances"][0][i],  # 余弦距离，越小越相关
        })
    return hits


if __name__ == "__main__":
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    emb = get_embedder()
    col = client.get_collection("archive_fixed")

    # 演示1：纯向量召回
    q = "档案库房改造工程的验收情况如何"
    print("查询：", q)
    for h in retrieve(col, q, emb, k=3):
        print(f"  [{h['archive_id']}] {h['category']} | {h['title']} | 距离 {h['distance']:.4f}")
        print(f"    {h['doc'][:50]}...")
    print()

    # 演示2：向量召回 + 分类过滤（只调「人事」类档案）
    q2 = "人员职务变动的相关安排"
    print("查询：", q2, "（限定分类=人事）")
    for h in retrieve(col, q2, emb, k=3, category="人事"):
        print(f"  [{h['archive_id']}] {h['category']} | {h['title']} | 距离 {h['distance']:.4f}")
        print(f"    {h['doc'][:50]}...")
