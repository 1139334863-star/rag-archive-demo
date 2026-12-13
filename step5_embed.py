# step5_embed.py —— 步骤5：加载本地 bge-m3 嵌入模型（对应档案「向量化」环节）
# 作用：把文本转成高维稠密向量，供向量库做相似度检索
# 关键点：直连 huggingface.co 会被墙(502)，这里通过 HF_ENDPOINT 走国内镜像 hf-mirror.com 下载

import os
import time

# 必须在导入 sentence_transformers 之前设置，让底层 huggingface_hub 走镜像
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from common import get_embedder, MODEL_NAME

if __name__ == "__main__":
    print("开始加载模型:", MODEL_NAME, "（首次会自动下载，约 2.3GB，请耐心等待）")
    t0 = time.time()
    emb = get_embedder()
    print(f"模型加载完成，耗时 {time.time() - t0:.1f}s")

    # 验证1：向量维度（bge-m3 输出 1024 维）
    v = emb.embed_documents(["档案数字化扫描", "今天天气不错"])
    print("向量维度:", len(v[0]))

    # 验证2：语义相近的句子相似度应明显高于无关句子（证明嵌入有效）
    import numpy as np
    a = np.array(emb.embed_query("档案数字化扫描"))
    b = np.array(emb.embed_query("纸质档案数字化加工"))
    c = np.array(emb.embed_query("今天天气不错"))
    print("相关句相似度（应较高）:", round(float(a @ b), 4))
    print("无关句相似度（应较低）:", round(float(a @ c), 4))
