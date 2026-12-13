# step8_rag.py —— 步骤8：RAG 问答（检索 + 生成，对应档案「咨询调档服务」）
# 流程：问题 -> 向量召回（步骤7）-> 把召回片段塞进提示词 -> LLM 基于片段作答
# 核心约束：提示词里明确要求「只用片段信息、禁止编造文档外内容」
#
# LLM 两种选择（二选一，通过环境变量/参数切换）：
#   A. DeepSeek API（按量付费、低价）：OpenAI 兼容接口，设 DEEPSEEK_API_KEY 即可
#   B. 本地大模型：如 Ollama（http://localhost:11434/v1）或 vLLM 起的本地服务，改 base_url 即可

import os

import chromadb

from common import CHROMA_DIR, get_embedder
from step7_retrieve import retrieve

SYSTEM_PROMPT = (
    "你是一名档案检索助手。请严格根据下面提供的【档案原文片段】回答用户问题。"
    "规则：1) 只能使用片段中的信息作答；2) 若片段中没有答案，直接回答“根据现有档案无法确认”，"
    "不要编造或补充任何文档外的信息；3) 回答末尾注明引用的档案编号。"
)


def build_prompt(question, hits):
    """把召回片段拼成带出处标注的上下文，再组装成提示词"""
    ctx = "\n\n".join(
        f"[档案编号 {h['archive_id']} · {h['category']} · {h['title']}]\n{h['doc']}"
        for h in hits
    )
    return f"【档案原文片段】\n{ctx}\n\n【用户问题】\n{question}\n\n请回答："


def answer_with_llm(question, hits, base_url, api_key, model):
    """调用 OpenAI 兼容接口的 LLM（DeepSeek 或本地服务通用）"""
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import SystemMessage, HumanMessage

    llm = ChatOpenAI(model=model, api_key=api_key, base_url=base_url, temperature=0)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT),
                       HumanMessage(content=build_prompt(question, hits))])
    return resp.content


if __name__ == "__main__":
    # 核心演示：同一问句，分别在「固定切分」和「语义切分」两个集合里检索 + 生成，
    # 直观对比切分策略对最终答案质量的影响。
    question = "档案库房改造工程验收时提出了哪些整改意见？"

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    emb = get_embedder()

    for name in ["archive_fixed", "archive_semantic"]:
        col = client.get_collection(name)
        hits = retrieve(col, question, emb, k=3)

        print("=" * 60)
        print(f"集合：{name}（召回 top3）")
        for i, h in enumerate(hits, 1):
            print(f"  #{i} [{h['archive_id']}] {h['doc'][:40].replace(chr(10), ' ')}...")

        if not api_key:
            print("  [提示] 未检测到 DEEPSEEK_API_KEY，跳过 LLM 生成。")
            print("  启用：set DEEPSEEK_API_KEY=sk-你的key 后重跑本脚本。")
            continue

        ans = answer_with_llm(
            question, hits,
            base_url="https://api.deepseek.com",
            api_key=api_key,
            model="deepseek-chat",
        )
        print(f"  --- LLM 回答 ---")
        print("  " + ans.replace("\n", "\n  "))
        print()
