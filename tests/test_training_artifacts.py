import json

import joblib
import numpy as np
import pandas as pd

from src.inference import load_model_bundle
from src.train import FEATURE_COLUMNS, TARGET_COLUMN, train


def _write_synthetic_training_csv(path, n_rows: int = 30) -> None:
    rng = np.random.default_rng(42)
    half = n_rows // 2
    rows = []
    for idx in range(n_rows):
        positive = idx >= half
        rows.append(
            {
                "Pregnancies": int(rng.integers(3, 9) if positive else rng.integers(0, 3)),
                "Glucose": float(rng.normal(165, 10) if positive else rng.normal(95, 10)),
                "BloodPressure": float(rng.normal(80, 6) if positive else rng.normal(68, 6)),
                "SkinThickness": 0.0 if idx % 6 == 0 else float(rng.normal(30, 5)),
                "Insulin": 0.0 if idx % 4 == 0 else float(rng.normal(150 if positive else 75, 15)),
                "BMI": float(rng.normal(34, 3) if positive else rng.normal(24, 3)),
                "DiabetesPedigreeFunction": float(rng.uniform(0.5, 1.2) if positive else rng.uniform(0.1, 0.4)),
                "Age": int(rng.integers(35, 65) if positive else rng.integers(21, 35)),
                TARGET_COLUMN: 1 if positive else 0,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_train_generates_shap_background_and_global_importance_artifacts(tmp_path):
    csv_path = tmp_path / "synthetic_diabetes.csv"
    _write_synthetic_training_csv(csv_path, n_rows=30)

    output_dir = tmp_path / "artifacts"
    returned_metrics = train(str(csv_path), output_dir=str(output_dir))

    model_path = output_dir / "glucosense_model.joblib"
    metrics_path = output_dir / "metrics.json"
    assert model_path.exists()
    assert metrics_path.exists()

    # Verify the model bundle passes existing validation and keeps required keys.
    validated_bundle = load_model_bundle(model_path)
    raw_bundle = joblib.load(model_path)
    assert {"model", "model_name", "feature_columns", "threshold"}.issubset(raw_bundle)
    assert validated_bundle["feature_columns"] == FEATURE_COLUMNS
    assert validated_bundle["threshold"] == 0.5
    assert validated_bundle["model_name"] in {
        "Logistic Regression",
        "Support Vector Machine",
        "Random Forest",
    }

    # Verify shap_background is serialized safely and reconstructs cleanly without NaNs.
    shap_background = raw_bundle["shap_background"]
    assert isinstance(shap_background, list)
    assert 0 < len(shap_background) <= 50
    assert all(isinstance(row, dict) for row in shap_background)

    background_df = pd.DataFrame(shap_background)
    assert list(background_df.columns) == FEATURE_COLUMNS
    assert not background_df.isna().any().any()

    # Verify metrics.json includes global SHAP importance and evaluation row count.
    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics == returned_metrics

    importance = saved_metrics["global_feature_importance"]
    assert isinstance(importance, list)
    assert len(importance) == len(FEATURE_COLUMNS)
    assert {item["feature"] for item in importance} == set(FEATURE_COLUMNS)

    scores = [float(item["mean_abs_shap"]) for item in importance]
    assert all(np.isfinite(score) and score >= 0.0 for score in scores)
    assert scores == sorted(scores, reverse=True)

    assert saved_metrics["global_importance_evaluation_rows"] == saved_metrics["test_metrics"]["test_rows"]
    assert saved_metrics["global_importance_evaluation_rows"] == 6
