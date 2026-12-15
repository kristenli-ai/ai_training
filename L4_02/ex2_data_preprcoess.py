import pandas as pd, re, json
from collections import Counter
import matplotlib.pyplot as plt


plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "SimHei"]  # 兼容 Mac 与 Windows 中文字体
plt.rcParams["axes.unicode_minus"] = False    # 解决负号显示问题

# 1. 加载本地 alpaca_10k.jsonl
records = []
with open("ex2_data_10k.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line.strip()))

df = pd.DataFrame(records)

# 2. 文本清洗函数
def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"\s+", " ", text)   # 多空格转1个空格
    return text.strip()

# 清洗 instruction / input / output
df["instruction"] = df["instruction"].apply(clean_text)
df["input"] = df["input"].apply(clean_text)
df["output"] = df["output"].apply(clean_text)

# 删除过短或缺失样本
df = df[df["output"].str.len() > 5]

# 去重
df = df.drop_duplicates(subset=["instruction", "input", "output"])

print("清洗后数据量:", len(df))

# 3. 保存清洗后的 JSONL
with open("data_clean.jsonl", "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        record = {
            "instruction": row["instruction"],
            "input": row["input"],
            "output": row["output"]
        }
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

# 4. 数据分析：输出长度分布 + 高频词
df["output_len"] = df["output"].apply(len)
plt.hist(df["output_len"], bins=30, color="skyblue", edgecolor="black")
plt.title("回答长度分布")
plt.xlabel("回答长度")
plt.ylabel("数量")
plt.show()

# 高频词统计（中文分词简单版：正则匹配汉字）
all_text = " ".join(df["output"].tolist())
words = re.findall(r"[\u4e00-\u9fa5]+", all_text)
counter = Counter(words)
print("Top 20 高频词汇:", counter.most_common(20))
