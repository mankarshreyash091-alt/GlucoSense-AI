"""Streamlit interface for the GlucoSense AI educational model."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path("glucosense_random_forest.pkl")

st.set_page_config(page_title="GlucoSense AI", page_icon="🧪", layout="centered")
st.title("GlucoSense AI")
st.subheader("Educational diabetes-risk model demo")
st.warning(
    "For education only — not a diagnosis or medical advice. Do not use this result "
    "to make healthcare decisions or enter real patient information."
)

if not MODEL_PATH.exists():
    st.error("Model not found. First run: python -m src.train --data data/raw/diabetes.csv")
    st.stop()

model = joblib.load(MODEL_PATH)

features = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

threshold = 0.5

with st.form("prediction_form"):
    st.caption("Enter a hypothetical example to explore how the model responds.")
    values = {
        "Pregnancies": st.number_input("Pregnancies", min_value=0, max_value=20, value=1),
        "Glucose": st.number_input("Glucose", min_value=0.0, max_value=300.0, value=120.0),
        "BloodPressure": st.number_input("Blood pressure (mm Hg)", min_value=0.0, max_value=200.0, value=70.0),
        "SkinThickness": st.number_input("Skin thickness (mm)", min_value=0.0, max_value=100.0, value=20.0),
        "Insulin": st.number_input("Insulin (mu U/ml)", min_value=0.0, max_value=1000.0, value=80.0),
        "BMI": st.number_input("BMI", min_value=0.0, max_value=100.0, value=25.0),
        "DiabetesPedigreeFunction": st.number_input(
            "Diabetes pedigree function", min_value=0.0, max_value=3.0, value=0.5
        ),
        "Age": st.number_input("Age (years)", min_value=1, max_value=120, value=30),
    }
    submitted = st.form_submit_button("Estimate model score")

if submitted:
    sample = pd.DataFrame([[values[column] for column in features]], columns=features)
    probability = float(model.predict_proba(sample)[0, 1])
    prediction = int(probability >= threshold)
    st.metric("Model-estimated score", f"{probability:.1%}")
    st.write(
        "The model's threshold-based class is **1**."
        if prediction
        else "The model's threshold-based class is **0**."
    )
    st.caption(
        "This is a model output on a limited historical dataset, not an individual's "
        "actual risk or a clinical assessment."
    )
