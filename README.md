# Diabetes Prediction - Phase 2

An educational classification project using the public Pima Indians Diabetes CSV included in `DATA/`. The research paper's private hospital data is not included, so this project does not claim to reproduce the paper's combined-data results.

## Phase 2 deliverables

- Leakage-aware preprocessing: selected zero measurements are treated as missing, then median-imputed and scaled inside the model pipeline.
- A stratified 80/20 holdout split.
- Cross-validated comparison of up to ten classifiers, with SMOTE applied only inside training folds.
- A short GridSearchCV tune of the best model selected by mean cross-validation F1.
- Holdout metrics, comparison CSV, confusion matrix, classification report, saved model, and JSON metadata.
- High-level design and Git-ready folder structure.

## Run

Use Python 3.12 or 3.13 for the simplest setup. The included run artifacts were produced with Python 3.15.0 and exact library versions are recorded in `MODELS/model_metadata.json`; retrain in your own environment before making strict reproducibility claims. From this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src\train.py
```

If `py -3.12` is not installed, create the environment with another supported Python version shown above.

## Results

After training, see:

- `metrics/cv_model_comparison.csv` - cross-validation comparison for each model.
- `metrics/test_confusion_matrix.csv` and `metrics/test_classification_report.txt` - held-out test results.
- `metrics/01_...png` through `metrics/08_...png` - model comparison, metric heatmap, precision-recall trade-off, confusion matrix, holdout metrics, ROC, and precision-recall charts.
- `MODELS/diabetes_risk_model.joblib` - selected, fitted preprocessing and classifier pipeline.
- `MODELS/model_metadata.json` - version, features, selection rule, split, tuning details, software versions, and test metrics.

Report the measured results from these files. The paper's reported results are references only. Small changes in library versions can also cause small changes in model results.

## Git / GitHub

This folder is prepared for Git. To create a repository from the ZIP after extracting it:

```powershell
git init -b main
git add .
git commit -m "Complete Phase 2 model pipeline"
```

To publish it, create an empty repository on GitHub, add its URL as the `origin` remote, and push the `main` branch. No GitHub repository has been created or published from this project.

## Input features

The eight Pima predictors are pregnancies, glucose, diastolic blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, and age. The target is `Class variable (0 or 1)`.

For glucose, blood pressure, skin thickness, insulin, and BMI, a zero is treated as a missing measurement and median-imputed. This is a project preprocessing assumption, not a clinical rule. SMOTE and all learned preprocessing are fitted within training folds; the final holdout test set is never oversampled.

## Limitations

This is a classroom demonstration, not a medical device, screening test, or diagnosis. The Pima dataset is small and population-specific; its results may not generalize to other people. A model probability is not an individual's clinical probability of having diabetes.

## Next phases

- Phase 3: add a user interface around the saved pipeline and validate inputs.
- Phase 4: document a clean environment and reproduce the run on another machine; deploy only if required by the course.
- Phase 5: complete the report, screenshots, and presentation of the measured results and limitations.
