# check_env.py —— 环境自检（对应档案业务里的"基础设施验收"）
# 作用：验证框架 / 向量库 / 嵌入模型三个层次都能正常 import，并检测 GPU 是否可用
import sys

print("Python:", sys.version)
print("解释器:", sys.executable)

# 每个元素：(模块名, 展示名)
deps = [
    ("langchain", "langchain"),
    ("langchain_community", "langchain-community"),
    ("langchain_chroma", "langchain-chroma"),
    ("langchain_openai", "langchain-openai"),
    ("langchain_text_splitters", "langchain-text-splitters"),
    ("langchain_huggingface", "langchain-huggingface"),
    ("langchain_experimental", "langchain-experimental"),
    ("chromadb", "chromadb"),
    ("sentence_transformers", "sentence-transformers"),
    ("torch", "torch"),
]

for mod, name in deps:
    try:
        m = __import__(mod)
        print(f"[OK]   {name:26s} {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"[MISS] {name:26s} {type(e).__name__}: {e}")

# 检测 CUDA（GPU 加速用；CPU 版 torch 会显示 False，同样正常）
try:
    import torch
    print("CUDA 可用:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch 未就绪:", e)
