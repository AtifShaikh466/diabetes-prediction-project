# Phase 2 Model Run Summary

- Selected model: **Logistic Regression** (version 1.0.0)
- Dataset: Pima Indians Diabetes Database.csv (768 rows); public Pima data only
- Selection: highest mean 5-fold CV F1; 3-fold GridSearchCV on the selected model
- Holdout: stratified 20% test split (154 rows), never oversampled
- Best parameters: `{"classifier__C": 0.1}`

## Cross-validation comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.772 | 0.658 | 0.724 | 0.689 | 0.843 |
| Support Vector Machine | 0.764 | 0.650 | 0.733 | 0.685 | 0.837 |
| Voting | 0.765 | 0.651 | 0.715 | 0.680 | 0.846 |
| AdaBoost | 0.762 | 0.646 | 0.715 | 0.678 | 0.833 |
| Random Forest | 0.770 | 0.667 | 0.687 | 0.676 | 0.821 |
| Bagging | 0.759 | 0.646 | 0.705 | 0.672 | 0.807 |
| XGBoost | 0.751 | 0.630 | 0.696 | 0.661 | 0.826 |
| K-Nearest Neighbors | 0.730 | 0.599 | 0.743 | 0.659 | 0.798 |
| Gaussian Naive Bayes | 0.743 | 0.623 | 0.673 | 0.645 | 0.826 |
| Decision Tree | 0.707 | 0.566 | 0.715 | 0.630 | 0.770 |

## Untouched holdout test metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.714 |
| Balanced Accuracy | 0.699 |
| Precision | 0.583 |
| Recall | 0.648 |
| F1 | 0.614 |
| Roc Auc | 0.808 |

> Educational demonstration only. These scores are from this project run, not from the reference paper, and do not support medical diagnosis.
