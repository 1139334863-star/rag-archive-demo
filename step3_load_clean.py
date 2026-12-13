# step3_load_clean.py —— 步骤3：文档加载 + 文本清洗（对应档案「著录拆解 + 质检」）
# 输入：data/ 下的原始 txt（步骤2 生成）
# 输出：内存中的清洗后文档列表（id / category / date / title / text）
# 验证：打印每份档案的元数据与正文字数，抽样展示一份清洗后的正文

from common import load_and_clean

if __name__ == "__main__":
    docs = load_and_clean()
    print(f"加载并清洗完成，共 {len(docs)} 份档案\n")

    # 验证1：元数据是否完整解析（著录项）
    print("=== 著录项解析结果 ===")
    for d in docs:
        print(f"[{d['id']}] {d['category']:>2} | {d['date']} | {d['title']} | 正文 {len(d['text'])} 字")

    # 验证2：抽样展示一份清洗后的正文，确认无多余空行/乱码
    print("\n=== 抽样：DA-2023-HY-008 清洗后正文 ===")
    for d in docs:
        if d["id"] == "DA-2023-HY-008":
            print(d["text"])
