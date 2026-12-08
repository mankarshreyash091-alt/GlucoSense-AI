"""Inference helpers for loading and scoring GlucoSense AI model bundles."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.train import ZERO_AS_MISSING

REQUIRED_BUNDLE_KEYS = {"model", "model_name", "feature_columns", "threshold"}


def _validate_finite_number(value: object, context: str) -> float:
    """Validate that a value is a non-boolean, finite real number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{context} must be a finite numeric value, got {value!r}.")
    numeric_value = float(value)
    if not math.isfinite(numeric_value):
        raise ValueError(f"{context} must be finite, got {value!r}.")
    return numeric_value


def validate_model_bundle(bundle: object, path: str | Path = "<bundle>") -> dict[str, object]:
    """Validate structure, metadata, and estimator capabilities of a model bundle."""
    if not isinstance(bundle, dict):
        raise ValueError(f"Invalid model bundle at {path}: expected a dict, got {type(bundle).__name__}.")

    missing = sorted(REQUIRED_BUNDLE_KEYS - set(bundle))
    if missing:
        raise ValueError(f"Invalid model bundle at {path}. Missing required keys: {missing}")

    model = bundle["model"]
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError("Invalid model bundle: 'model' must support predict_proba().")

    model_name = bundle["model_name"]
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            "Invalid model bundle: 'model_name' must be a non-empty string."
        )

    feature_columns = bundle["feature_columns"]
    if (
        not isinstance(feature_columns, list)
        or not feature_columns
        or not all(isinstance(col, str) and bool(col.strip()) for col in feature_columns)
    ):
        raise ValueError(
            "Invalid model bundle: 'feature_columns' must be a non-empty list of column names."
        )
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError(
            "Invalid model bundle: 'feature_columns' must not contain duplicate feature names."
        )

    threshold = bundle["threshold"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float, np.number))
        or not (0.0 <= float(threshold) <= 1.0)
    ):
        raise ValueError(
            "Invalid model bundle: 'threshold' must be a number between 0 and 1."
        )

    return bundle


def load_model_bundle(path: str | Path) -> dict[str, object]:
    """Load and validate the serialized model bundle from disk."""
    bundle_path = Path(path)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}.")
    bundle = joblib.load(bundle_path)
    return validate_model_bundle(bundle, path=bundle_path)


def prepare_sample(
    values: Mapping[str, float],
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Build a single-row DataFrame matching training zero-to-missing handling."""
    columns = list(feature_columns)
    if not columns or not all(isinstance(col, str) and bool(col.strip()) for col in columns):
        raise ValueError("feature_columns must be a non-empty sequence of column names.")
    if len(set(columns)) != len(columns):
        raise ValueError("feature_columns must not contain duplicate feature names.")

    missing_features = [column for column in columns if column not in values]
    if missing_features:
        raise ValueError(f"Input values are missing required features: {missing_features}")

    validated_row = [
        _validate_finite_number(values[column], f"Input value for feature '{column}'")
        for column in columns
    ]
    sample = pd.DataFrame([validated_row], columns=columns)
    zero_cols = [column for column in ZERO_AS_MISSING if column in sample.columns]
    if zero_cols:
        sample[zero_cols] = sample[zero_cols].replace(0, np.nan)
    return sample


def predict_risk(
    bundle: Mapping[str, object],
    values: Mapping[str, float],
) -> tuple[float, int]:
    """Score a single input mapping and return (probability, thresholded_class)."""
    if not isinstance(bundle, Mapping):
        raise ValueError(f"Invalid model bundle: expected a mapping, got {type(bundle).__name__}.")
    validated_bundle = validate_model_bundle(dict(bundle))

    feature_columns = validated_bundle["feature_columns"]
    threshold = float(validated_bundle["threshold"])
    model = validated_bundle["model"]

    sample = prepare_sample(values, feature_columns)
    probabilities = np.asarray(model.predict_proba(sample))
    if probabilities.ndim != 2 or probabilities.shape != (len(sample), 2):
        raise ValueError(
            f"Invalid prediction shape from predict_proba(): expected ({len(sample)}, 2), "
            f"got {probabilities.shape}."
        )
    if probabilities.dtype == bool:
        raise ValueError("Invalid class-1 probability from predict_proba(): boolean output is not allowed.")

    probability = _validate_finite_number(
        probabilities[0, 1],
        "Invalid class-1 probability from predict_proba()",
    )
    if not (0.0 <= probability <= 1.0):
        raise ValueError(
            f"Invalid class-1 probability from predict_proba(): expected value between 0 and 1, got {probability!r}."
        )

    prediction = int(probability >= threshold)
    return probability, prediction
