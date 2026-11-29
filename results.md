# Results

Evaluated on 12,123 trials (9,672 train / 2,451 test) using TrialBench's original
train/test split. Features include trial design fields and 2,048-bit Morgan molecular
fingerprints. The sentiment comparison uses scores produced by the DeBERTa V3 zero-shot
classifier run on a capped subset of PubMed abstracts (up to 20 articles per trial,
~58,000 articles total across 6,589 trials that had any PubMed coverage).

## Without sentiment

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.670 | 0.573 | 0.446 | 0.502 | 0.698 |
| Random Forest | 0.687 | 0.687 | 0.292 | 0.410 | 0.787 |
| **XGBoost** | **0.755** | **0.654** | **0.726** | **0.688** | **0.845** |

## With sentiment

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.668 | 0.569 | 0.445 | 0.500 | 0.691 |
| Random Forest | 0.691 | 0.707 | 0.288 | 0.410 | 0.798 |
| **XGBoost** | **0.749** | **0.649** | **0.711** | **0.679** | **0.842** |

## Sentiment impact

| Model | Without sentiment | With sentiment | Δ ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.698 | 0.691 | −0.007 |
| Random Forest | 0.787 | 0.798 | **+0.011** |
| XGBoost | 0.845 | 0.842 | −0.003 |

Sentiment adds a small positive signal for Random Forest (+1.1pp ROC-AUC) but has
negligible effect on XGBoost and slightly hurts logistic regression. The molecular
fingerprints and trial design features carry most of the predictive weight.

## Notes

- **XGBoost** is the best-performing model across both variants, reaching ROC-AUC 0.845.
- 54% of trials (6,589) had at least one scorable PubMed article; the remaining 46%
  contribute zero-count sentiment features, which the models handle as a distinct value.
- Article counts are capped at 20 per trial, covering the most relevant pre-trial
  discussion. The full collected corpus is 766,694 articles; scoring all of it would
  require significantly more compute time.
- Success (label = 1) is the positive class. Confusion matrices use rows for actual
  labels, columns for predictions, ordered `[failure, success]`.
