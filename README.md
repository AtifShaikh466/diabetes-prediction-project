# Diabetes Prediction Project

An educational classification project using the public Pima Indians Diabetes CSV included in `DATA/`. The research paper's private hospital data is not included, so this project does not claim to reproduce the paper's combined-data results.

## Phase 2 deliverables

- Leakage-aware preprocessing: selected zero measurements are treated as missing, then median-imputed and scaled inside the model pipeline.
- A stratified 80/20 holdout split.
- Cross-validated comparison of up to ten classifiers, with SMOTE applied only inside training folds.
- A short GridSearchCV tune of the best model selected by mean cross-validation F1.
- Holdout metrics, comparison CSV, confusion matrix, classification report, saved model, and JSON metadata.
- High-level design and Git-ready folder structure.
- Streamlit web interface in `app/streamlit_app.py`, integrated with the saved Phase 2 model pipeline.

## Run

The model and project were reproduced with Python 3.13.17. The exact package versions are pinned in `requirements.txt` and the training environment is recorded in `MODELS/model_metadata.json`. Use Python 3.13 for the closest match. From this folder:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src\train.py
python -m streamlit run app\streamlit_app.py
```

The first command should report Python 3.13.x. If it reports another version, install/select Python 3.13 before creating the environment.

If the model already exists under `MODELS/`, you can skip training and start only the interface with:

```powershell
python -m streamlit run app\streamlit_app.py
```

## Results

After training, see:

- `metrics/cv_model_comparison.csv` - cross-validation comparison for each model.
- `metrics/test_confusion_matrix.csv` and `metrics/test_classification_report.txt` - held-out test results.
- `metrics/Graphs/01_...png` through `metrics/Graphs/08_...png` - model comparison, metric heatmap, precision-recall trade-off, confusion matrix, holdout metrics, ROC, and precision-recall charts.
- `MODELS/diabetes_risk_model.joblib` - selected, fitted preprocessing and classifier pipeline.
- `MODELS/model_metadata.json` - version, features, selection rule, split, tuning details, software versions, and test metrics.
- `app/streamlit_app.py` - local form that validates inputs and calls the saved model pipeline.
- `docs/` - revised Phase 1 proposal slides and PDF.

Report the measured results from these files. The paper's reported results are references only. Small changes in library versions can also cause small changes in model results.

## Git / GitHub

Keep the project source, public dataset, saved model, metadata, and dependency file in the GitHub repository. Do not upload `.venv/`; it is ignored by `.gitignore`. To create a repository from a fresh copy:

```powershell
git init -b main
git add .
git commit -m "Complete Phase 2 model pipeline"
```

If you already created the repository on GitHub, update it with the changed files and commit them. Confirm that `app/streamlit_app.py`, `MODELS/diabetes_risk_model.joblib`, `MODELS/model_metadata.json`, and `requirements.txt` are present in the repository before deploying.

## Phase 4: reproducibility and deployment

The Phase 2 training script was rerun under Python 3.13.17 with the pinned package versions. It selected Logistic Regression again and reproduced the recorded holdout metrics (accuracy 0.714, recall 0.648, F1 0.614, ROC-AUC 0.808). This checks repeatability for this fixed dataset, seed, split, and software environment; it does not establish clinical validity or generalization.

To deploy on Streamlit Community Cloud:

1. Push/commit the project files to a GitHub repository that your Streamlit account can access.
2. In Streamlit Community Cloud, choose **Create app** and select that repository and branch.
3. Set the app file path to `app/streamlit_app.py`.
4. In **Advanced settings**, choose Python 3.13 to match the reproduced environment, then deploy.
5. After it starts, try a few example inputs and confirm that the model prediction renders without an error.

The app runs on the hosting server after deployment. Submitted measurements reach that server for prediction. The app does not save them, but users should not enter real patient data. The interface is a classroom demonstration, not a diagnosis tool.

## Input features

The eight Pima predictors are pregnancies, glucose, diastolic blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, and age. The target is `Class variable (0 or 1)`.

For glucose, blood pressure, skin thickness, insulin, and BMI, a zero is treated as a missing measurement and median-imputed. This is a project preprocessing assumption, not a clinical rule. SMOTE and all learned preprocessing are fitted within training folds; the final holdout test set is never oversampled.

## Limitations

This is a classroom demonstration, not a medical device, screening test, or diagnosis. The Pima dataset is small and population-specific; its results may not generalize to other people. A model probability is not an individual's clinical probability of having diabetes.

## Remaining phases

- Phase 3: integrated Streamlit interface verified locally with the saved model.
- Phase 4: training rerun and dependency versions aligned; deploy the app and verify its hosted version.
- Phase 5: complete the report, screenshots, and presentation of measured results and limitations.
