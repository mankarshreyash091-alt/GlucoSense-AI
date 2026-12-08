"""SHAP explainability helpers for GlucoSense AI scikit-learn pipelines.

This module is independent of Streamlit and explains positive-class (class 1)
probabilities from the full fitted pipeline.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.train import FEATURE_COLUMNS, ZERO_AS_MISSING

MAX_BACKGROUND_SAMPLES = 50
ADDITIVITY_TOLERANCE = 1e-4


def _normalize_frame(
    data: pd.DataFrame,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Return a float64 copy ordered by feature_columns with clinical zeros set to NaN."""
    missing = [column for column in feature_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Input data is missing required feature columns: {missing}")
    if data.empty:
        raise ValueError("Input data must contain at least one row.")

    frame = data[list(feature_columns)].copy()
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    zero_cols = [column for column in ZERO_AS_MISSING if column in frame.columns]
    if zero_cols:
        frame[zero_cols] = frame[zero_cols].replace(0, np.nan)

    return frame.astype(float)


def _prepare_for_shap(
    pipeline: Pipeline,
    data: pd.DataFrame,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Apply zero-to-missing normalization and the pipeline's fitted imputer."""
    normalized = _normalize_frame(data, feature_columns)

    if not hasattr(pipeline, "named_steps") or "imputer" not in pipeline.named_steps:
        raise ValueError("Pipeline must include a fitted 'imputer' step.")

    imputer = pipeline.named_steps["imputer"]
    imputed_array = imputer.transform(normalized)
    imputed_frame = pd.DataFrame(
        imputed_array,
        columns=list(feature_columns),
        index=normalized.index,
    ).astype(float)

    if imputed_frame.isna().any().any():
        raise ValueError("Prepared SHAP input still contains NaN values after imputation.")

    return imputed_frame


def _make_probability_predictor(
    pipeline: Pipeline,
    feature_columns: Sequence[str],
) -> Callable[[np.ndarray | pd.DataFrame], np.ndarray]:
    """Wrap the full pipeline's predict_proba to return class-1 probabilities."""
    ordered_columns = list(feature_columns)

    def predict_positive_proba(inputs: np.ndarray | pd.DataFrame) -> np.ndarray:
        frame = (
            inputs[ordered_columns].copy()
            if isinstance(inputs, pd.DataFrame)
            else pd.DataFrame(inputs, columns=ordered_columns)
        )
        probabilities = np.asarray(pipeline.predict_proba(frame), dtype=float)
        if probabilities.ndim != 2 or probabilities.shape[1] < 2:
            raise ValueError(
                f"Expected predict_proba output with shape (n_samples, >= 2), got {probabilities.shape}."
            )
        class1_probs = probabilities[:, 1]
        if not np.all(np.isfinite(class1_probs)) or np.any((class1_probs < 0.0) | (class1_probs > 1.0)):
            raise ValueError("Pipeline predicted invalid or non-finite class-1 probabilities.")
        return class1_probs

    return predict_positive_proba


def build_background_data(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series | None = None,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    max_samples: int = MAX_BACKGROUND_SAMPLES,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a reproducible, NaN-free background sample from X_train only."""
    if max_samples < 1:
        raise ValueError("max_samples must be at least 1.")

    capped_samples = min(max_samples, MAX_BACKGROUND_SAMPLES, len(X_train))
    if capped_samples < 1:
        raise ValueError("X_train must contain at least one row to build background data.")

    if len(X_train) == capped_samples:
        sampled = X_train
    elif y_train is not None and y_train.nunique() >= 2:
        stratify_target = y_train.loc[X_train.index]
        min_class_count = int(stratify_target.value_counts().min())
        if capped_samples >= stratify_target.nunique() and min_class_count >= 2:
            sampled, _ = train_test_split(
                X_train,
                train_size=capped_samples,
                random_state=random_state,
                stratify=stratify_target,
            )
        else:
            sampled = X_train.sample(n=capped_samples, random_state=random_state)
    else:
        sampled = X_train.sample(n=capped_samples, random_state=random_state)

    return _prepare_for_shap(pipeline, sampled, feature_columns).reset_index(drop=True)


def create_probability_explainer(
    pipeline: Pipeline,
    background_data: pd.DataFrame,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> shap.Explainer:
    """Create a SHAP Explainer with an Independent masker over class-1 probabilities."""
    ordered_columns = list(feature_columns)
    prepared_background = _prepare_for_shap(pipeline, background_data, ordered_columns)
    masker = shap.maskers.Independent(
        prepared_background,
        max_samples=len(prepared_background),
    )
    predict_fn = _make_probability_predictor(pipeline, ordered_columns)
    return shap.Explainer(
        predict_fn,
        masker,
        feature_names=ordered_columns,
    )


def _extract_shap_matrix(
    explanation: shap.Explanation,
    expected_rows: int,
    expected_features: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract and validate (base_values, shap_values) from a SHAP Explanation."""
    values = np.asarray(explanation.values, dtype=float)
    base_values = np.asarray(explanation.base_values, dtype=float).reshape(-1)

    if values.shape != (expected_rows, expected_features):
        raise ValueError(
            f"Unexpected SHAP values shape {values.shape}; expected {(expected_rows, expected_features)}."
        )
    if base_values.shape != (expected_rows,):
        raise ValueError(
            f"Unexpected SHAP base_values shape {base_values.shape}; expected {(expected_rows,)}."
        )
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(base_values)):
        raise ValueError("SHAP explanation contains non-finite values.")

    return base_values, values


def explain_prediction(
    pipeline: Pipeline,
    background_data: pd.DataFrame,
    sample: pd.DataFrame,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
    additivity_tolerance: float = ADDITIVITY_TOLERANCE,
) -> dict[str, object]:
    """Explain one sample's class-1 probability and verify SHAP additivity."""
    if len(sample) != 1:
        raise ValueError(f"explain_prediction expects exactly 1 row, got {len(sample)}.")

    ordered_columns = list(feature_columns)
    normalized_sample = _normalize_frame(sample, ordered_columns)
    prepared_sample = _prepare_for_shap(pipeline, normalized_sample, ordered_columns)

    predicted_probability = float(pipeline.predict_proba(normalized_sample)[0, 1])
    if not np.isfinite(predicted_probability) or not (0.0 <= predicted_probability <= 1.0):
        raise ValueError(f"Invalid predicted probability: {predicted_probability}.")

    explainer = create_probability_explainer(pipeline, background_data, ordered_columns)
    explanation = explainer(prepared_sample)

    base_values, shap_matrix = _extract_shap_matrix(
        explanation,
        expected_rows=1,
        expected_features=len(ordered_columns),
    )
    base_value = float(base_values[0])
    shap_values = shap_matrix[0]

    reconstructed_probability = base_value + float(np.sum(shap_values))
    if abs(reconstructed_probability - predicted_probability) > additivity_tolerance:
        raise ValueError(
            "SHAP additivity check failed: "
            f"base_value ({base_value:.6f}) + sum(shap_values) ({float(np.sum(shap_values)):.6f}) "
            f"= {reconstructed_probability:.6f} != predicted_probability ({predicted_probability:.6f})."
        )

    feature_values = {
        column: float(prepared_sample.iloc[0][column])
        for column in ordered_columns
    }

    return {
        "base_value": base_value,
        "shap_values": shap_values,
        "feature_columns": ordered_columns,
        "feature_values": feature_values,
        "predicted_probability": predicted_probability,
    }


def compute_global_importance(
    pipeline: Pipeline,
    background_data: pd.DataFrame,
    X_eval: pd.DataFrame,
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> list[dict[str, object]]:
    """Compute mean absolute SHAP values across X_eval sorted highest to lowest."""
    ordered_columns = list(feature_columns)
    prepared_eval = _prepare_for_shap(pipeline, X_eval, ordered_columns)

    explainer = create_probability_explainer(pipeline, background_data, ordered_columns)
    explanation = explainer(prepared_eval)

    _, shap_matrix = _extract_shap_matrix(
        explanation,
        expected_rows=len(prepared_eval),
        expected_features=len(ordered_columns),
    )

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    if not np.all(np.isfinite(mean_abs_shap)):
        raise ValueError("Global SHAP importance contains non-finite values.")

    importance = [
        {"feature": column, "mean_abs_shap": float(score)}
        for column, score in zip(ordered_columns, mean_abs_shap)
    ]
    importance.sort(key=lambda item: float(item["mean_abs_shap"]), reverse=True)
    return importance
