"""Train, compare, tune, and save the Phase 2 diabetes prediction models."""

from __future__ import annotations

import json
import platform
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "DATA" / "Pima Indians Diabetes Database.csv"
MODEL_DIR = ROOT / "MODELS"
METRICS_DIR = ROOT / "metrics"
RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"
TARGET = "Class variable (0 or 1)"
FEATURES = [
    "Number of times pregnant",
    "Plasma glucose concentration a 2 hours in an oral glucose tolerance test",
    "Diastolic blood pressure (mm Hg)",
    "Triceps skin fold thickness (mm)",
    "2-Hour serum insulin (mu U/ml)",
    "Body mass index (weight in kg/(height in m)^2)",
    "Diabetes pedigree function",
    "Age (years)",
]
ZERO_AS_MISSING = [
    "Plasma glucose concentration a 2 hours in an oral glucose tolerance test",
    "Diastolic blood pressure (mm Hg)",
    "Triceps skin fold thickness (mm)",
    "2-Hour serum insulin (mu U/ml)",
    "Body mass index (weight in kg/(height in m)^2)",
]


def replace_invalid_zeros(values: pd.DataFrame) -> pd.DataFrame:
    """Treat zero values in Pima clinical measurements as missing values."""
    cleaned = values.copy()
    for column in ZERO_AS_MISSING:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].replace(0, np.nan)
    return cleaned


def build_pipeline(classifier) -> Pipeline:
    """Keep every learned transformation and SMOTE inside each training fold."""
    return Pipeline(
        steps=[
            ("zero_to_missing", FunctionTransformer(replace_invalid_zeros, validate=False)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", classifier),
        ]
    )


def get_candidates() -> dict[str, object]:
    candidates: dict[str, object] = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=RANDOM_STATE, n_jobs=1),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE, max_depth=5),
        "Bagging": BaggingClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=1),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "XGBoost": None,
        "Voting": VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                ("rf", RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1)),
                ("svm", CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), cv=3)),
            ],
            voting="soft",
        ),
        "Support Vector Machine": SVC(random_state=RANDOM_STATE),
        "Gaussian Naive Bayes": GaussianNB(),
    }
    try:
        from xgboost import XGBClassifier

        candidates["XGBoost"] = XGBClassifier(
            n_estimators=160,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    except ImportError:
        warnings.warn("xgboost is not installed; XGBoost will be skipped.", stacklevel=1)
    return {name: model for name, model in candidates.items() if model is not None}


def tuning_grid(name: str) -> dict[str, list]:
    grids = {
        "Logistic Regression": {"classifier__C": [0.1, 1.0, 10.0]},
        "Random Forest": {"classifier__max_depth": [None, 5, 8], "classifier__min_samples_leaf": [1, 3]},
        "K-Nearest Neighbors": {"classifier__n_neighbors": [5, 9, 13]},
        "Decision Tree": {"classifier__max_depth": [3, 5, 8], "classifier__min_samples_leaf": [1, 3]},
        "Bagging": {"classifier__n_estimators": [75, 150]},
        "AdaBoost": {"classifier__n_estimators": [75, 150], "classifier__learning_rate": [0.5, 1.0]},
        "XGBoost": {"classifier__max_depth": [2, 3, 4], "classifier__n_estimators": [100, 160]},
        "Voting": {"classifier__voting": ["soft"]},
        "Support Vector Machine": {"classifier__C": [0.5, 1.0, 2.0], "classifier__kernel": ["rbf"]},
        "Gaussian Naive Bayes": {"classifier__var_smoothing": [1e-10, 1e-9, 1e-8]},
    }
    return grids[name]


def save_phase2_graphs(
    comparison: pd.DataFrame,
    test_metrics: dict[str, float],
    y_test: pd.Series,
    predicted: np.ndarray,
    probability: np.ndarray,
    output_dir: Path,
    selected_name: str,
) -> list[Path]:
    """Save eight concise training and holdout charts into the metrics folder."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    cv = comparison.sort_values("cv_f1_mean").reset_index(drop=True)
    metric_columns = [
        "cv_accuracy_mean", "cv_precision_mean", "cv_recall_mean", "cv_f1_mean", "cv_roc_auc_mean"
    ]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

    # 1. Side-by-side comparison of all cross-validation metrics.
    fig, ax = plt.subplots(figsize=(13, 8))
    y_positions = np.arange(len(cv))
    bar_height = 0.15
    for index, (column, label) in enumerate(zip(metric_columns, metric_labels)):
        ax.barh(y_positions + (index - 2) * bar_height, cv[column], height=bar_height, label=label)
    ax.set_yticks(y_positions, labels=cv["model"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean score")
    ax.set_title("Model Comparison - 5-Fold Cross-Validation")
    ax.legend(ncol=3)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "01_all_model_metrics.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); created.append(path)

    # 2. F1 ranking with fold-to-fold variation.
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(cv["model"], cv["cv_f1_mean"], xerr=cv["cv_f1_std"], capsize=3, color="steelblue")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean CV F1 (error bars show fold-to-fold variation)")
    ax.set_title("Model Ranking by Cross-Validation F1")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "02_f1_ranking.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); created.append(path)

    # 3. Heatmap of the cross-validation scores.
    heat = cv.set_index("model")[metric_columns].copy()
    heat.columns = metric_labels
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(heat.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(metric_labels)), labels=metric_labels)
    ax.set_yticks(range(len(heat.index)), labels=heat.index)
    ax.set_title("Cross-Validation Metrics Heatmap")
    for row in range(heat.shape[0]):
        for column in range(heat.shape[1]):
            ax.text(column, row, f"{heat.iloc[row, column]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, label="Score")
    fig.tight_layout()
    path = output_dir / "03_metrics_heatmap.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); created.append(path)

    # 4. Precision-recall trade-off for each model.
    fig, ax = plt.subplots(figsize=(8, 6))
    points = ax.scatter(cv["cv_recall_mean"], cv["cv_precision_mean"], c=cv["cv_f1_mean"], cmap="viridis", s=100)
    for _, row in cv.iterrows():
        ax.annotate(row["model"], (row["cv_recall_mean"], row["cv_precision_mean"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Mean CV Recall"); ax.set_ylabel("Mean CV Precision")
    ax.set_title("Precision-Recall Trade-off Across Models")
    fig.colorbar(points, ax=ax, label="Mean CV F1")
    ax.grid(linestyle="--", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "04_precision_recall_comparison.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); created.append(path)

    # 5. Holdout confusion matrix.
    matrix = confusion_matrix(y_test, predicted, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Predicted 0", "Predicted 1"])
    ax.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
    ax.set_title("Confusion Matrix - Holdout Test Set")
    for row in range(2):
        for column in range(2):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=15)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    path = output_dir / "05_confusion_matrix.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); created.append(path)

    # 6. Holdout test metrics for the selected model.
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [name.replace("_", " ").title() for name in test_metrics]
    values = list(test_metrics.values())
    bars = ax.bar(labels, values, color="darkorange")
    ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title(f"Holdout Test Metrics - {selected_name}")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "06_holdout_metrics.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); created.append(path)

    # 7. ROC curve for the selected model on the untouched holdout set.
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probability)
    roc_score = auc(false_positive_rate, true_positive_rate)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(false_positive_rate, true_positive_rate, label=f"Model ROC-AUC = {roc_score:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance line")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate / Recall")
    ax.set_title("ROC Curve - Holdout Test Set"); ax.legend()
    ax.grid(linestyle="--", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "07_roc_curve.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); created.append(path)

    # 8. Precision-recall curve for the selected model on holdout data.
    precision, recall, _ = precision_recall_curve(y_test, probability)
    positive_rate = float(np.mean(y_test))
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(recall, precision, label="Selected model")
    ax.axhline(positive_rate, linestyle="--", color="gray", label=f"Positive-class rate = {positive_rate:.2f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve - Holdout Test Set"); ax.legend()
    ax.grid(linestyle="--", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "08_precision_recall_curve.png"
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig); created.append(path)
    return created


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    missing_columns = set(FEATURES + [TARGET]) - set(data.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")
    X, y = data[FEATURES].copy(), data[TARGET].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain both classes encoded as 0 and 1.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
    results = []
    candidates = get_candidates()
    for name, estimator in candidates.items():
        scores = cross_validate(
            build_pipeline(clone(estimator)), X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=1, return_train_score=False, error_score="raise",
        )
        results.append({
            "model": name,
            **{f"cv_{metric}_mean": float(np.mean(scores[f"test_{metric}"])) for metric in scoring},
            **{f"cv_{metric}_std": float(np.std(scores[f"test_{metric}"])) for metric in scoring},
        })
        print(f"Compared {name}: mean CV F1={results[-1]['cv_f1_mean']:.3f}")

    comparison = pd.DataFrame(results).sort_values(["cv_f1_mean", "cv_roc_auc_mean"], ascending=False)
    selected_name = str(comparison.iloc[0]["model"])
    selected_pipeline = build_pipeline(clone(candidates[selected_name]))
    search = GridSearchCV(
        selected_pipeline,
        param_grid=tuning_grid(selected_name),
        scoring="f1",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    final_model = search.best_estimator_
    predicted = final_model.predict(X_test)
    probability = final_model.predict_proba(X_test)[:, 1]
    test_metrics = {
        "accuracy": float(accuracy_score(y_test, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(METRICS_DIR / "cv_model_comparison.csv", index=False)
    pd.DataFrame(confusion_matrix(y_test, predicted, labels=[0, 1]), index=["actual_0", "actual_1"], columns=["predicted_0", "predicted_1"]).to_csv(METRICS_DIR / "test_confusion_matrix.csv")
    (METRICS_DIR / "test_classification_report.txt").write_text(
        classification_report(y_test, predicted, target_names=["No diabetes (0)", "Diabetes (1)"], zero_division=0),
        encoding="utf-8",
    )
    joblib.dump(final_model, MODEL_DIR / "diabetes_risk_model.joblib")
    metadata = {
        "model_name": selected_name,
        "model_version": MODEL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATA_PATH.name,
        "dataset_scope": "Public Pima Indians Diabetes CSV only; private research-paper data not included.",
        "rows": int(len(data)),
        "features": FEATURES,
        "target": TARGET,
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "cv_folds_for_comparison": 5,
        "selection_rule": "Highest mean cross-validation F1; ROC-AUC breaks ties.",
        "smote": "Applied within each training fold by imbalanced-learn Pipeline; never applied to holdout test data.",
        "invalid_zero_handling": f"Zero values treated as missing for: {ZERO_AS_MISSING}",
        "best_params": search.best_params_,
        "best_tuning_cv_f1": float(search.best_score_),
        "holdout_test_metrics": test_metrics,
        "test_rows": int(len(y_test)),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "imbalanced_learn": __import__("imblearn").__version__,
            "xgboost": __import__("xgboost").__version__,
            "joblib": joblib.__version__,
        },
    }
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    summary = [
        "# Phase 2 Model Run Summary",
        "",
        f"- Selected model: **{selected_name}** (version {MODEL_VERSION})",
        f"- Dataset: {DATA_PATH.name} ({len(data)} rows); public Pima data only",
        f"- Selection: highest mean 5-fold CV F1; 3-fold GridSearchCV on the selected model",
        f"- Holdout: stratified 20% test split ({len(y_test)} rows), never oversampled",
        f"- Best parameters: `{json.dumps(search.best_params_, sort_keys=True)}`",
        "",
        "## Cross-validation comparison",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in comparison.itertuples(index=False):
        summary.append(
            f"| {row.model} | {row.cv_accuracy_mean:.3f} | {row.cv_precision_mean:.3f} | "
            f"{row.cv_recall_mean:.3f} | {row.cv_f1_mean:.3f} | {row.cv_roc_auc_mean:.3f} |"
        )
    summary.extend(["", "## Untouched holdout test metrics", "", "| Metric | Score |", "|---|---:|"])
    summary.extend(f"| {name.replace('_', ' ').title()} | {value:.3f} |" for name, value in test_metrics.items())
    summary.extend([
        "",
        "> Educational demonstration only. These scores are from this project run, not from the reference paper, and do not support medical diagnosis.",
        "",
    ])
    (METRICS_DIR / "model_selection_summary.md").write_text("\n".join(summary), encoding="utf-8")
    graph_paths = save_phase2_graphs(
        comparison, test_metrics, y_test, predicted, probability, METRICS_DIR / "Graphs", selected_name
    )
    print("\nCross-validation comparison:")
    print(comparison[["model", "cv_accuracy_mean", "cv_precision_mean", "cv_recall_mean", "cv_f1_mean", "cv_roc_auc_mean"]].to_string(index=False))
    print(f"\nSelected: {selected_name}\nBest tuning parameters: {search.best_params_}")
    print("Holdout test metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.3f}")
    print(f"\nSaved model and metadata under {MODEL_DIR}")
    print(f"Saved {len(graph_paths)} graphs under {METRICS_DIR}")


if __name__ == "__main__":
    main()
