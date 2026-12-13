# step9_evaluate.py —— 步骤9：评估（对比两套切分方案的召回效果，项目核心结论）
# 方法：准备若干「测试问句 + 应命中档案」的标准答案，分别在两套集合里召回，
#       统计目标档案的名次与距离，量化比较固定切分 vs 语义切分。
# 注：这里做的是「检索层评估」（无需 LLM）；若要评估「回答质量」，需先配好步骤8 的 LLM。

import chromadb

from common import CHROMA_DIR, get_embedder
from step7_retrieve import retrieve

# (测试问句, 标准答案档案编号) —— 由数据作者标注的 ground truth
TEST_CASES = [
    ("档案库房改造工程验收提出了哪些整改意见？", "DA-2020-GC-021"),
    ("王某某被任命为什么职务？", "DA-2022-FW-005"),
    ("档案数字化加工服务合同的标的是什么？", "DA-2021-HT-032"),
    ("李某某是否符合退休条件？", "DA-2022-RS-007"),
    ("2022年度考核的优秀等次有几人？", "DA-2023-RS-002"),
]


def recall_at_k(collection, embedder, question, target_id, k=3):
    """返回 (名次, 距离)；若目标未进前 k 则返回 (None, None)"""
    hits = retrieve(collection, question, embedder, k=k)
    for rank, h in enumerate(hits, start=1):
        if h["archive_id"] == target_id:
            return rank, h["distance"]
    return None, None


if __name__ == "__main__":
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    emb = get_embedder()
    col_fixed = client.get_collection("archive_fixed")
    col_sem = client.get_collection("archive_semantic")

    print(f"{'测试问句':<36}{'固定切分':<22}{'语义切分'}")
    print("-" * 80)
    fixed_hits = sem_hits = 0
    for q, target in TEST_CASES:
        r1, d1 = recall_at_k(col_fixed, emb, q, target)
        r2, d2 = recall_at_k(col_sem, emb, q, target)
        f = f"#{r1} / {d1:.4f}" if r1 else "未命中"
        s = f"#{r2} / {d2:.4f}" if r2 else "未命中"
        fixed_hits += bool(r1)
        sem_hits += bool(r2)
        print(f"{q:<36}{f:<22}{s}")
    print("-" * 80)
    print(f"召回命中率（top3）：固定切分 {fixed_hits}/{len(TEST_CASES)}，语义切分 {sem_hits}/{len(TEST_CASES)}")
