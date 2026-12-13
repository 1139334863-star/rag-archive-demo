# step6_store.py —— 步骤6：把两种切分结果分别存入两个独立的 Chroma 集合（对应档案「入库/上架」）
# 集合1 archive_fixed    —— 存方案①固定切分的块
# 集合2 archive_semantic —— 存方案②语义切分的块
# 每个块都带上元数据（档号/分类/日期/标题/块序号/切分方案），供步骤7 做元数据过滤检索

import chromadb

from common import CHROMA_DIR, load_and_clean, get_embedder
from step4_chunk import fixed_chunks, semantic_chunks


def build_collection(client, name, chunks, embedder):
    """把一批切分块写入名为 name 的集合。先删旧集合保证可重复运行（幂等）"""
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    ids = [f"{c['id']}#{c['chunk_index']}" for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [{
        "archive_id": c["id"],
        "category": c["category"],
        "date": c["date"],
        "title": c["title"],
        "chunk_index": c["chunk_index"],
        "scheme": c["scheme"],
    } for c in chunks]
    embeddings = embedder.embed_documents(documents)  # 批量向量化（bge-m3 支持批处理）
    col.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    return col


if __name__ == "__main__":
    docs = load_and_clean()
    emb = get_embedder()

    fixed = fixed_chunks(docs)
    sem = semantic_chunks(docs, emb)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    build_collection(client, "archive_fixed", fixed, emb)
    build_collection(client, "archive_semantic", sem, emb)

    print(f"集合 archive_fixed    ：{len(fixed)} 块")
    print(f"集合 archive_semantic ：{len(sem)} 块")
    print("两套集合均已持久化到", CHROMA_DIR)
