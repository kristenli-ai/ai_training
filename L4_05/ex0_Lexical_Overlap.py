#pip install torchtext rouge-score torchmetrics[text]
#BLEU计算
from torchtext.data.metrics import bleu_score

candidate_corpus = [['My', 'full', 'pytorch', 'test'], ['Another', 'Sentence']]

references_corpus = [[['My', 'full', 'pytorch', 'test'], ['Completely', 'Different']], [['No', 'Match']]]

score = bleu_score(candidate_corpus, references_corpus)

print(f"BLEU: {score:.4f}")

# ROUGE计算
#pip install rouge-score
from rouge_score import rouge_scorer
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
scores = scorer.score("The quick brown fox jumps over the lazy dog",
                      "The fast brown fox leaps over the sleepy dog")
print(f"ROUGE1计算: {scores['rouge1'].fmeasure:.4f}")  # ROUGE-1 F1
print(f"ROUGEL计算: {scores['rougeL'].fmeasure:.4f}")  # ROUGE-L F1


#METEOR计算
#pip install evaluate

import evaluate

meteor = evaluate.load('meteor')

predictions = ["The dog is hiding under the table"]
references = ["The dog is under the table"]

results = meteor.compute(predictions=predictions,references=references)
print(results)
