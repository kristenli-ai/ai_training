
#BERTScore计算
#pip install bert-score
from bert_score import score

cands = ["今天天气很冷"]
refs = ["今天气温很低"]

P, R, F1 = score(cands, refs, lang="zh")
print(f"P={P.mean():.4f}, R={R.mean():.4f}, F1={F1.mean():.4f}")
#多次评估用 BERTScorer 对象缓存模型，避免重复加载
from bert_score import BERTScorer

scorer = BERTScorer(lang="zh", rescale_with_baseline=True)
P, R, F1 = scorer.score(cands, refs)
print("BERTScore计算:",P,R,F1)

#MoverScore计算
#pip install moverscore
from moverscore_v2 import get_idf_dict, word_mover_score

# 数据准备同上
references = "This is a reference text example."
translations = "This is a candidate text example."

idf_dict_ref = get_idf_dict(references)
idf_dict_hyp = get_idf_dict(translations)

scores = word_mover_score(
    references,
    translations,
    idf_dict_ref,
    idf_dict_hyp,
    stop_words=[],
    n_gram=1,
    remove_subwords=True
)

print("MoverScore计算:",scores)

#BLEURT计算
#pip install git+https://github.com/lucadiliello/bleurt-pytorch.git

import torch
from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer
# 加载模型和分词器（以 tiny-512 为例）
model = BleurtForSequenceClassification.from_pretrained("lucadiliello/bleurt-tiny-512")
tokenizer = BleurtTokenizer.from_pretrained("lucadiliello/bleurt-tiny-512")
references = ["a bird chirps by the window", "this is a random sentence"]
candidates = ["a bird chirps by the window", "this looks like a random sentence"]
model.eval()
with torch.no_grad():
    inputs = tokenizer(references, candidates, padding='longest', return_tensors='pt')
    scores = model(**inputs).logits.flatten().tolist()
print("BLEURT计算:",scores)  # 输出类似 [0.86, 0.72]
