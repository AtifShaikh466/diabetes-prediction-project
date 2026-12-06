# Phase 2 - High-Level Design

## Scope

Train and compare binary classifiers on the public Pima Indians Diabetes CSV. The private 300-row dataset used in the reference paper is unavailable in this project and is not part of the experiment.

## Training flow

```mermaid
flowchart LR
    A[Public Pima CSV] --> B[Validate columns and target]
    B --> C[Stratified 80/20 train-test split]
    C --> D[Training folds: replace selected zero measurements with missing]
    D --> E[Median imputation and scaling]
    E --> F[SMOTE on each training fold only]
    F --> G[Compare up to 10 classifiers with 5-fold CV]
    G --> H[Select by mean CV F1; tune with GridSearchCV]
    H --> I[Evaluate once on untouched holdout test set]
    I --> J[Save pipeline, metrics, and model metadata]
```

## Main components

| Component | Responsibility |
|---|---|
| `DATA/` | Contains the public Pima CSV used in this run. |
| `src/train.py` | Validates data, builds the leakage-aware pipeline, compares models, tunes the selected model, and writes artifacts. |
| `MODELS/` | Stores the fitted pipeline and machine-readable metadata. |
| `metrics/` | Stores cross-validation results and holdout evaluation outputs. |

## Prediction interface for Phase 3

Phase 3 can load `MODELS/diabetes_risk_model.joblib`, accept the same eight features in the same order, validate numeric inputs, and show the prediction with an educational-use disclaimer. The saved object contains preprocessing and the classifier together so the app can call `predict` and `predict_proba` without reimplementing training-time transformations.

## Reproducibility and safeguards

- Fixed random seed: 42.
- Stratified train/test split: 80/20.
- Five-fold stratified cross-validation for comparison.
- Imputation, scaling, and SMOTE are inside an imbalanced-learn pipeline, so validation folds and holdout data do not train those steps.
- Selection metric: mean cross-validation F1; ROC-AUC is used only as a tie-breaker. Recall and the other metrics are reported so false-negative tradeoffs remain visible.
- No patient records are collected or transmitted by this training workflow.
