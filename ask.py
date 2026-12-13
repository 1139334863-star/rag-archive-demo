# ask.py —— 交互式使用入口：输入问题 → 向量召回 + LLM 回答
# 用法：双击 run_demo.bat，或命令行 `python ask.py`
# 这是整个 Demo 的"前台"，让你像用搜索引擎一样体验档案智能检索。

import os

import chromadb

from common import CHROMA_DIR, get_embedder
from step7_retrieve import retrieve
from step8_rag import answer_with_llm

API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")


def main():
    print("=" * 56)
    print("  档案智能检索 RAG Demo —— 交互式问答")
    print("=" * 56)
    print("  直接输入问题即可，例如：库房改造验收提了哪些整改意见")
    print("  常用命令：")
    print("    /semantic  切换语义切分集合（默认，效果更好）")
    print("    /fixed     切换固定切分集合（可对比效果）")
    print("    /quit      退出")
    print("-" * 56)

    print("正在加载嵌入模型 bge-m3（首次约 30-60 秒，请稍候）...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    emb = get_embedder()
    col = client.get_collection("archive_semantic")
    col_name = "archive_semantic"
    print("模型加载完成，可以开始提问了！\n")

    while True:
        try:
            q = input("你的问题 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not q:
            continue
        low = q.lower()
        if low in ("/quit", "/exit", "q", "quit", "exit", "退出"):
            print("再见！")
            break
        if low == "/fixed":
            col = client.get_collection("archive_fixed")
            col_name = "archive_fixed"
            print("已切换到【固定切分】集合\n")
            continue
        if low == "/semantic":
            col = client.get_collection("archive_semantic")
            col_name = "archive_semantic"
            print("已切换到【语义切分】集合\n")
            continue

        hits = retrieve(col, q, emb, k=3)
        print(f"\n--- 命中的档案片段（{col_name} · top3）---")
        for i, h in enumerate(hits, 1):
            print(f"  #{i} [{h['archive_id']}] {h['category']} | {h['title']}")
            print(f"      {h['doc'][:70].replace(chr(10), ' ')}")

        if API_KEY:
            print("\n--- AI 回答 ---")
            ans = answer_with_llm(
                q, hits,
                base_url="https://api.deepseek.com",
                api_key=API_KEY,
                model="deepseek-chat",
            )
            print(ans)
        else:
            print("\n（未配置 DEEPSEEK_API_KEY，仅展示召回片段）")
        print()


if __name__ == "__main__":
    main()
