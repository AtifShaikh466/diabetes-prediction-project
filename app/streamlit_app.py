"""Local educational web interface for the saved Phase 2 model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "MODELS" / "diabetes_risk_model.joblib"
METADATA_PATH = PROJECT_ROOT / "MODELS" / "model_metadata.json"

# The Phase 2 artifact was created by running src/train.py as a script. In
# that run, joblib recorded this transformer as __main__.replace_invalid_zeros.
# Define the same function in the app module before loading the artifact so the
# existing model remains loadable without retraining.
ZERO_AS_MISSING = [
    "Plasma glucose concentration a 2 hours in an oral glucose tolerance test",
    "Diastolic blood pressure (mm Hg)",
    "Triceps skin fold thickness (mm)",
    "2-Hour serum insulin (mu U/ml)",
    "Body mass index (weight in kg/(height in m)^2)",
]


def replace_invalid_zeros(values: pd.DataFrame) -> pd.DataFrame:
    """Match the preprocessing function embedded in the saved Phase 2 model."""
    cleaned = values.copy()
    for column in ZERO_AS_MISSING:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].replace(0, np.nan)
    return cleaned


# Streamlit executes the page as a module named ``main``; older joblib files
# may resolve functions through the process's ``__main__`` module instead.
setattr(sys.modules["__main__"], "replace_invalid_zeros", replace_invalid_zeros)


@st.cache_resource
def load_model_and_metadata():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model files are missing. Make sure MODELS/ contains "
            "diabetes_risk_model.joblib and model_metadata.json."
        )
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


st.set_page_config(page_title="Diabetes Prediction Demo", page_icon="🧪", layout="centered")
st.title("Diabetes Prediction - Educational Demo")
st.write(
    "Enter the eight measurements used by the Pima dataset. The app sends these values "
    "to the saved preprocessing-and-model pipeline and displays its class prediction."
)
st.warning(
    "This is a classroom prototype, not a medical test or diagnosis. It was trained on a "
    "small, population-specific dataset and has not been clinically validated. The displayed "
    "model probability is uncalibrated and is not a person's clinical risk."
)

try:
    model, metadata = load_model_and_metadata()
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.caption(
    f"Model: {metadata['model_name']} | Version: {metadata['model_version']} | "
    f"Training rows: {metadata['rows']}"
)

with st.expander("Input units"):
    st.markdown(
        "- Pregnancies: count\n"
        "- Glucose: mg/dL\n"
        "- Diastolic blood pressure: mmHg\n"
        "- Skin thickness: mm\n"
        "- Insulin: μU/mL\n"
        "- BMI: kg/m²\n"
        "- Diabetes pedigree function: dataset score\n"
        "- Age: years"
    )

with st.form("prediction_form"):
    st.subheader("Enter dataset measurements")
    left, right = st.columns(2)
    with left:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
        glucose = st.number_input("Glucose (mg/dL)", min_value=1.0, max_value=400.0, value=120.0, step=1.0)
        blood_pressure = st.number_input("Diastolic blood pressure (mmHg)", min_value=1.0, max_value=200.0, value=72.0, step=1.0)
        skin_thickness = st.number_input("Skin thickness (mm)", min_value=1.0, max_value=120.0, value=20.0, step=1.0)
    with right:
        insulin = st.number_input("Insulin (μU/mL)", min_value=1.0, max_value=1000.0, value=80.0, step=1.0)
        bmi = st.number_input("BMI (kg/m²)", min_value=1.0, max_value=100.0, value=30.0, step=0.1)
        pedigree = st.number_input("Diabetes pedigree function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
        age = st.number_input("Age (years)", min_value=21, max_value=100, value=30, step=1)
    submitted = st.form_submit_button("Get model prediction", type="primary", width="stretch")

if submitted:
    values = {
        "Number of times pregnant": int(pregnancies),
        "Plasma glucose concentration a 2 hours in an oral glucose tolerance test": float(glucose),
        "Diastolic blood pressure (mm Hg)": float(blood_pressure),
        "Triceps skin fold thickness (mm)": float(skin_thickness),
        "2-Hour serum insulin (mu U/ml)": float(insulin),
        "Body mass index (weight in kg/(height in m)^2)": float(bmi),
        "Diabetes pedigree function": float(pedigree),
        "Age (years)": int(age),
    }
    try:
        input_row = pd.DataFrame([[values[name] for name in metadata["features"]],], columns=metadata["features"])
        predicted_class = int(model.predict(input_row)[0])
        if predicted_class == 1:
            st.error("Model output: class 1 (diabetes-positive in the training dataset)")
        else:
            st.success("Model output: class 0 (diabetes-negative in the training dataset)")
        if hasattr(model, "predict_proba"):
            positive_probability = float(model.predict_proba(input_row)[0, 1])
            st.metric("Uncalibrated model probability for class 1", f"{positive_probability:.1%}")
        st.caption("This output is for demonstrating the model only; it should not guide health decisions.")
    except Exception as exc:
        st.error(f"The model could not process these values: {exc}")

st.divider()
st.caption(
    "This app does not save entered values. If deployed online, the values are sent to the app host "
    "for prediction; do not enter real patient data."
)
