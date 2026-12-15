# -*- coding: utf-8 -*-
"""
离线版 LLM 自动化评估脚本（含进度显示）
----------------------------------------------------
✅ 完全不依赖 Hugging Face Hub
✅ 所有指标离线计算：
   - BLEU (sacrebleu)
   - ROUGE (rouge-score)
   - BERTScore (可选，若已缓存)
   - Accuracy / F1 / Exact Match
✅ tqdm 进度条：实时显示计算进度
"""

import argparse                               # 命令行参数解析
import sacrebleu                              # BLEU 计算（离线）
from rouge_score import rouge_scorer          # ROUGE 计算（离线）
from sklearn.metrics import accuracy_score, f1_score  # 分类指标
from tqdm import tqdm                          # ✅ 进度条库

try:
    from tabulate import tabulate              # 表格输出（可选）
    use_tabulate = True
except ImportError:
    use_tabulate = False

# --------------------------------------------------------------
# 1️⃣ 计算 BLEU 分数（完全离线）
# --------------------------------------------------------------
def compute_bleu(preds, refs):
    """使用 sacrebleu 计算整体 BLEU 分数"""
    bleu = sacrebleu.corpus_bleu(preds, [refs])  # 批量计算语料级 BLEU
    return bleu.score / 100.0                    # 转为 0~1 范围

# --------------------------------------------------------------
# 2️⃣ 计算 ROUGE 分数（逐条计算，显示进度）
# --------------------------------------------------------------
def compute_rouge(preds, refs):
    """使用 rouge-score 计算 ROUGE-1 / ROUGE-2 / ROUGE-L"""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge1_list, rouge2_list, rougel_list = [], [], []

    print("🔸 正在计算 ROUGE 分数...")
    for p, r in tqdm(zip(preds, refs), total=len(preds), desc="计算ROUGE", ncols=100):
        scores = scorer.score(r, p)                     # 对每对样本计算ROUGE
        rouge1_list.append(scores['rouge1'].fmeasure)   # 累积 ROUGE-1
        rouge2_list.append(scores['rouge2'].fmeasure)   # 累积 ROUGE-2
        rougel_list.append(scores['rougeL'].fmeasure)   # 累积 ROUGE-L

    # 平均化后返回
    return {
        "rouge1": sum(rouge1_list) / len(rouge1_list),
        "rouge2": sum(rouge2_list) / len(rouge2_list),
        "rougeL": sum(rougel_list) / len(rougel_list),
    }

# --------------------------------------------------------------
# 3️⃣ BERTScore（可选，若 evaluate 缓存已存在则可用）
# --------------------------------------------------------------
def compute_bertscore(preds, refs, lang="en"):
    """若 evaluate 库可用，则计算 BERTScore"""
    try:
        import evaluate
        print("🔸 正在计算 BERTScore...")
        bertscore = evaluate.load("bertscore")
        results = bertscore.compute(predictions=preds, references=refs, lang=lang)
        return {
            "Precision": sum(results["precision"]) / len(results["precision"]),
            "Recall": sum(results["recall"]) / len(results["recall"]),
            "F1": sum(results["f1"]) / len(results["f1"]),
        }
    except Exception:
        print("⚠️ BERTScore 模型不可用，已跳过。")
        return {"Precision": 0.0, "Recall": 0.0, "F1": 0.0}

# --------------------------------------------------------------
# 4️⃣ Accuracy / F1 / Exact Match
# --------------------------------------------------------------
def compute_accuracy(preds, refs):
    """计算准确率"""
    return accuracy_score(refs, preds)

def compute_f1(preds, refs):
    """计算宏平均 F1"""
    return f1_score(refs, preds, average="macro")

def compute_em(preds, refs):
    """计算 Exact Match 完全匹配率"""
    return sum([p.strip() == r.strip() for p, r in zip(preds, refs)]) / len(preds)

# --------------------------------------------------------------
# 5️⃣ 主程序入口
# --------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线评估 LLM 输出结果 (BLEU/ROUGE/BERTScore/Accuracy/F1/EM)")
    parser.add_argument("--pred", type=str, required=True, help="预测结果文件路径，每行一个预测")
    parser.add_argument("--ref", type=str, required=True, help="参考答案文件路径，每行一个参考")
    parser.add_argument("--lang", type=str, default="zh", help="BERTScore 语言 (默认 zh，可设 en)")
    args = parser.parse_args()

    # 读取文件并显示加载进度
    print("📂 正在加载预测与参考文件...")
    with open(args.pred, encoding="utf-8") as f:
        preds = [line.strip() for line in tqdm(f, desc="加载预测文件", ncols=100) if line.strip()]
    with open(args.ref, encoding="utf-8") as f:
        refs = [line.strip() for line in tqdm(f, desc="加载参考文件", ncols=100) if line.strip()]

    print("\n🔹 正在计算各项评估指标 (离线模式)...\n")

    # 各项指标计算
    bleu = compute_bleu(preds, refs)
    rouge = compute_rouge(preds, refs)
    bert = compute_bertscore(preds, refs, lang=args.lang)
    acc = compute_accuracy(preds, refs)
    f1 = compute_f1(preds, refs)
    em = compute_em(preds, refs)

    # 汇总结果
    results = [
        ["BLEU", bleu],
        ["ROUGE-1", rouge["rouge1"]],
        ["ROUGE-2", rouge["rouge2"]],
        ["ROUGE-L", rouge["rougeL"]],
        ["BERTScore-P", bert["Precision"]],
        ["BERTScore-R", bert["Recall"]],
        ["BERTScore-F1", bert["F1"]],
        ["Accuracy", acc],
        ["F1 (macro)", f1],
        ["Exact Match", em],
    ]

    # 输出结果
    print("\n=== 📊 离线自动化评估结果 ===\n")
    if use_tabulate:
        print(tabulate(results, headers=["指标", "分数"], floatfmt=".4f", tablefmt="github"))
    else:
        for k, v in results:
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
