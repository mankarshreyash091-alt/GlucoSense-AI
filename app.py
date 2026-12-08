"""Streamlit interface for the GlucoSense AI educational model."""
from collections.abc import Sequence
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.explain import explain_prediction
from src.inference import load_model_bundle, predict_risk, prepare_sample
from src.train import ZERO_AS_MISSING

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "glucosense_model.joblib"
METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
FORM_FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]


def validate_form_feature_schema(
    bundle_features: Sequence[str],
    form_features: Sequence[str] = FORM_FEATURE_COLUMNS,
) -> None:
    """Validate that loaded model bundle feature names and order match the form."""
    if list(bundle_features) != list(form_features):
        raise ValueError(
            "Loaded model bundle feature schema does not match the form inputs. "
            f"Expected {list(form_features)}, got {list(bundle_features)}."
        )


@st.cache_resource
def get_model_bundle(path: Path) -> dict[str, object]:
    """Cache the validated model bundle across Streamlit reruns."""
    return load_model_bundle(path)


@st.cache_data
def load_metrics(path: Path) -> dict[str, object] | None:
    """Safely load evaluation and global SHAP metrics from artifacts/metrics.json."""
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def is_valid_global_importance(
    importance_rows: object,
    eval_rows: object,
) -> bool:
    """Validate global SHAP importance rows and optional evaluation row count."""
    if not isinstance(importance_rows, list) or not importance_rows:
        return False

    for item in importance_rows:
        if not isinstance(item, dict):
            return False
        feature = item.get("feature")
        score = item.get("mean_abs_shap")
        if not isinstance(feature, str) or not feature.strip():
            return False
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(float(score))
            or float(score) < 0.0
        ):
            return False

    if eval_rows is not None and (
        isinstance(eval_rows, bool) or not isinstance(eval_rows, int) or eval_rows <= 0
    ):
        return False

    return True


def plot_global_importance(importance_rows: list[dict[str, object]]) -> plt.Figure:
    """Plot horizontal bar chart of mean absolute SHAP values (highest at top)."""
    sorted_rows = sorted(
        importance_rows,
        key=lambda item: float(item["mean_abs_shap"]),
        reverse=True,
    )
    labels = [str(item["feature"]) for item in sorted_rows]
    scores = [float(item["mean_abs_shap"]) for item in sorted_rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, scores, color="#2b6cb0")
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute SHAP contribution to model-estimated class-1 probability")
    ax.set_title("Global Feature Importance (Historical Test Set)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_local_explanation(
    explanation: dict[str, object],
    entered_values: dict[str, float],
) -> plt.Figure:
    """Plot a diverging horizontal bar chart for one prediction's SHAP contributions."""
    feature_columns = list(explanation["feature_columns"])
    shap_values = [float(val) for val in explanation["shap_values"]]
    model_values = dict(explanation["feature_values"])
    base_value = float(explanation["base_value"])
    predicted_probability = float(explanation["predicted_probability"])

    rows = sorted(
        zip(feature_columns, shap_values, strict=True),
        key=lambda pair: abs(pair[1]),
        reverse=True,
    )

    labels = []
    contributions = []
    colors = []
    for column, contrib in rows:
        entered_val = float(entered_values[column])
        model_val = float(model_values[column])
        if column in ZERO_AS_MISSING and entered_val == 0.0:
            labels.append(f"{column} (entered 0 -> imputed {model_val:g})")
        else:
            labels.append(f"{column} ({model_val:g})")
        contributions.append(contrib)
        colors.append("#c53030" if contrib > 0 else "#2b6cb0")

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(labels, contributions, color=colors)
    ax.invert_yaxis()
    ax.axvline(0.0, color="#4a5568", linewidth=1, linestyle="--")
    ax.set_xlabel("SHAP contribution to class-1 probability (relative to baseline)")
    ax.set_title(
        f"Individual Explanation (Baseline {base_value:.1%} -> Output {predicted_probability:.1%})"
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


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

try:
    bundle = get_model_bundle(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load model bundle: {exc}")
    st.stop()

model = bundle["model"]
model_name = str(bundle["model_name"])
features = list(bundle["feature_columns"])
threshold = float(bundle["threshold"])

try:
    validate_form_feature_schema(features)
except ValueError as exc:
    st.error(f"{exc} Re-run: python -m src.train --data data/raw/diabetes.csv")
    st.stop()

st.caption(f"Selected model: **{model_name}** (decision threshold: {threshold:.2f})")

with st.form("prediction_form"):
    st.caption("Enter a hypothetical example to explore how the model responds.")
    st.caption(
        f"Note: Zero values in {', '.join(ZERO_AS_MISSING)} are treated as missing "
        "measurements and imputed by the model."
    )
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
    try:
        validate_form_feature_schema(features, list(values.keys()))
        probability, prediction = predict_risk(bundle, values)
    except ValueError as exc:
        st.error(f"Could not compute model prediction: {exc}")
        st.stop()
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

    st.subheader("Individual Prediction Explanation (SHAP)")
    raw_background = bundle.get("shap_background")
    if not isinstance(raw_background, list) or not raw_background:
        st.warning(
            "Individual SHAP explanation is unavailable because this model bundle does not "
            "include background data. Re-run: python -m src.train --data data/raw/diabetes.csv"
        )
    else:
        try:
            sample = prepare_sample(values, features)
            background_df = pd.DataFrame(raw_background)[features]
            explanation = explain_prediction(model, background_df, sample, features)

            explanation_features = list(explanation["feature_columns"])
            base_value = float(explanation["base_value"])
            final_probability = float(explanation["predicted_probability"])
            shap_values = [float(val) for val in explanation["shap_values"]]
            model_values = dict(explanation["feature_values"])

            if len(explanation_features) != len(shap_values):
                raise ValueError("Mismatched SHAP feature_columns and shap_values lengths.")

            positive_sum = sum(val for val in shap_values if val > 0)
            negative_sum = sum(val for val in shap_values if val < 0)
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Baseline output", f"{base_value:.1%}")
            col2.metric("Positive pushes", f"{positive_sum:+.1%}")
            col3.metric("Negative pushes", f"{negative_sum:+.1%}")
            col4.metric("Final model output", f"{final_probability:.1%}")

            imputed_columns = [
                col
                for col in explanation_features
                if col in ZERO_AS_MISSING and float(values[col]) == 0.0
            ]
            if imputed_columns:
                st.info(
                    "Zero values entered for "
                    f"{', '.join(imputed_columns)} were treated as missing measurements "
                    "and replaced by the training-set median before scoring and SHAP calculation."
                )

            fig = plot_local_explanation(explanation, values)
            try:
                st.pyplot(fig)
            finally:
                plt.close(fig)

            breakdown_rows = []
            for column, contrib in zip(explanation_features, shap_values, strict=True):
                entered_val = float(values[column])
                model_val = float(model_values[column])
                was_imputed = column in ZERO_AS_MISSING and entered_val == 0.0
                breakdown_rows.append(
                    {
                        "Feature": column,
                        "Entered value": f"{entered_val:g}",
                        "Model value (after imputation)": (
                            f"{model_val:g} (imputed from 0)" if was_imputed else f"{model_val:g}"
                        ),
                        "SHAP contribution": f"{contrib:+.4f}",
                        "Direction": (
                            "Pushes higher" if contrib > 0 else ("Pushes lower" if contrib < 0 else "Neutral")
                        ),
                    }
                )
            st.dataframe(pd.DataFrame(breakdown_rows), hide_index=True)
            st.caption(
                "These SHAP values explain how this educational model weighted the inputs "
                "using patterns from a limited historical dataset; they do not represent "
                "medical causes, diagnoses, or personal clinical risk."
            )
        except Exception as exc:
            st.warning(f"Could not compute or display individual SHAP explanation: {exc}")

st.divider()
st.subheader("Global Feature Importance (SHAP)")
metrics = load_metrics(METRICS_PATH)
global_importance = metrics.get("global_feature_importance") if metrics else None
eval_rows = metrics.get("global_importance_evaluation_rows") if metrics else None

if not is_valid_global_importance(global_importance, eval_rows):
    st.warning(
        "Global SHAP feature importance is unavailable. Re-run: "
        "python -m src.train --data data/raw/diabetes.csv"
    )
else:
    fig = None
    try:
        if eval_rows is not None:
            st.caption(
                f"Computed across {eval_rows} held-out test rows from the historical dataset."
            )
        fig = plot_global_importance(global_importance)
        st.pyplot(fig)
        st.caption(
            "Global SHAP importance shows which features had the largest average impact on "
            "this model's class-1 probability across historical test examples—not medical "
            "causation, diagnoses, or clinical risk factors."
        )
    except Exception as exc:
        st.warning(f"Global SHAP visualization is temporarily unavailable: {exc}")
    finally:
        if fig is not None:
            plt.close(fig)
