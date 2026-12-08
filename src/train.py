"""Train and evaluate baseline diabetes-risk classification models.

This educational workflow is not intended for clinical use.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COLUMN = "Outcome"
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the expected CSV and validate its schema."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Add the public dataset as data/raw/diabetes.csv."
        )

    data = pd.read_csv(path)
    required = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    data = data[required].copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data[ZERO_AS_MISSING] = data[ZERO_AS_MISSING].replace(0, np.nan)
    data = data.dropna(subset=[TARGET_COLUMN])
    valid_targets = set(data[TARGET_COLUMN].unique())
    if not valid_targets.issubset({0, 1}):
        raise ValueError(f"{TARGET_COLUMN} must contain only 0 and 1; found {valid_targets}")

    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN].astype(int)
    if y.nunique() != 2:
        raise ValueError("The dataset must contain both target classes.")
    return X, y


def build_candidates() -> dict[str, Pipeline]:
    """Create preprocessing/model pipelines to avoid leakage across CV folds."""
    def pipeline(model: object) -> Pipeline:
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", model),
            ]
        )

    return {
        "Logistic Regression": pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        ),
        "Support Vector Machine": pipeline(
            CalibratedClassifierCV(
                estimator=SVC(kernel="rbf", class_weight="balanced", random_state=42),
                method="sigmoid",
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                ensemble=False,
            )
        ),
        "Random Forest": pipeline(
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )
        ),
    }


def train(data_path: str, output_dir: str = "artifacts") -> dict[str, object]:
    X, y = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidates()
    comparison: dict[str, float] = {}

    for name, estimator in candidates.items():
        scores = cross_val_score(
            estimator, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=None
        )
        comparison[name] = float(scores.mean())
        print(f"{name}: mean CV ROC-AUC = {scores.mean():.3f} (± {scores.std():.3f})")

    best_name = max(comparison, key=comparison.get)
    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)

    # Import lazily inside train() to avoid a circular import with src.explain,
    # which imports FEATURE_COLUMNS and ZERO_AS_MISSING from this module.
    from src.explain import build_background_data, compute_global_importance

    # Build the SHAP background solely from X_train so X_test remains untouched
    # for evaluation and global importance scoring.
    shap_background = build_background_data(
        best_model,
        X_train,
        y_train=y_train,
        feature_columns=FEATURE_COLUMNS,
    )
    global_importance = compute_global_importance(
        best_model,
        shap_background,
        X_test,
        feature_columns=FEATURE_COLUMNS,
    )

    probabilities = best_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "selected_model": best_name,
        "selection_metric": "mean 5-fold cross-validation ROC-AUC",
        "cross_validation_roc_auc": comparison,
        "test_metrics": {
            "roc_auc": float(roc_auc_score(y_test, probabilities)),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
            "decision_threshold": 0.5,
            "test_rows": int(len(y_test)),
        },
        "feature_columns": FEATURE_COLUMNS,
        "global_feature_importance": global_importance,
        "global_importance_evaluation_rows": int(len(X_test)),
        "note": "Educational evaluation only; not evidence of clinical validity.",
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": FEATURE_COLUMNS,
            "threshold": 0.5,
            # Store background rows as plain Python dicts so joblib artifacts remain
            # serialization-safe across pandas versions and app.py never reads raw CSVs.
            "shap_background": shap_background.to_dict(orient="records"),
        },
        output / "glucosense_model.joblib",
    )
    with (output / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\nHeld-out test metrics")
    print(json.dumps(metrics["test_metrics"], indent=2))
    print(f"\nSaved model and metrics to: {output.resolve()}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GlucoSense AI baseline models.")
    parser.add_argument("--data", default="data/raw/diabetes.csv", help="Path to diabetes CSV.")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for model artifacts.")
    args = parser.parse_args()
    train(args.data, args.output_dir)


if __name__ == "__main__":
    main()
