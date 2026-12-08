import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import src.inference as inference
from src.train import FEATURE_COLUMNS, TARGET_COLUMN, train

REPO_ROOT = Path(__file__).resolve().parent.parent
APP_SOURCE = REPO_ROOT / "app.py"


def _write_synthetic_dataset(path: Path, n_rows: int = 30) -> None:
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


@pytest.fixture(scope="module")
def synthetic_artifacts_dir(tmp_path_factory) -> Path:
    """Train one deterministic synthetic model and artifacts once for app UI tests."""
    base_dir = tmp_path_factory.mktemp("synthetic_training")
    csv_path = base_dir / "synthetic_diabetes.csv"
    artifacts_dir = base_dir / "artifacts"
    _write_synthetic_dataset(csv_path, n_rows=30)
    train(str(csv_path), output_dir=str(artifacts_dir))
    return artifacts_dir


@pytest.fixture()
def isolated_app(tmp_path: Path, synthetic_artifacts_dir: Path, monkeypatch) -> tuple[Path, Path, Path]:
    """Stage an isolated copy of app.py pointing MODEL_PATH and METRICS_PATH into tmp_path."""
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    app_file = tmp_path / "app.py"
    shutil.copy2(APP_SOURCE, app_file)

    artifacts_dir = tmp_path / "artifacts"
    shutil.copytree(synthetic_artifacts_dir, artifacts_dir)

    return app_file, artifacts_dir / "glucosense_model.joblib", artifacts_dir / "metrics.json"


def _find_number_input(at: AppTest, label: str):
    for widget in at.number_input:
        if widget.label == label:
            return widget
    raise AssertionError(f"Number input with label {label!r} not found.")


def _submit_form(at: AppTest) -> AppTest:
    for button in at.button:
        if button.label == "Estimate model score":
            return button.click().run()
    raise AssertionError("Submit button 'Estimate model score' not found.")


def test_app_loads_and_renders_global_shap_section(isolated_app):
    app_file, _, _ = isolated_app
    at = AppTest.from_file(str(app_file), default_timeout=10).run()

    assert not at.exception
    assert not at.error

    subheaders = [item.value for item in at.subheader]
    assert "Global Feature Importance (SHAP)" in subheaders

    captions = [item.value for item in at.caption]
    assert any("6 held-out test rows" in text for text in captions)
    assert any("not medical causation" in text for text in captions)

    warnings = [item.value for item in at.warning]
    assert not any("Global SHAP feature importance is unavailable" in text for text in warnings)


def test_normal_prediction_displays_score_class_and_individual_shap(isolated_app):
    app_file, _, _ = isolated_app
    at = AppTest.from_file(str(app_file), default_timeout=10).run()

    at = _submit_form(at)
    assert not at.exception
    assert not at.error

    metric_labels = {item.label: item.value for item in at.metric}
    assert "Model-estimated score" in metric_labels
    assert metric_labels["Model-estimated score"].endswith("%")
    assert "Baseline output" in metric_labels
    assert "Positive pushes" in metric_labels
    assert "Negative pushes" in metric_labels
    assert "Final model output" in metric_labels

    markdown_texts = [item.value for item in at.markdown]
    assert any("The model's threshold-based class is" in text for text in markdown_texts)

    subheaders = [item.value for item in at.subheader]
    assert "Individual Prediction Explanation (SHAP)" in subheaders

    assert len(at.dataframe) == 1
    breakdown = at.dataframe[0].value
    assert len(breakdown) == 8
    assert "SHAP contribution" in breakdown.columns
    assert not at.info


def test_zero_clinical_input_shows_imputation_notice_and_breakdown_note(isolated_app):
    app_file, _, _ = isolated_app
    at = AppTest.from_file(str(app_file), default_timeout=10).run()

    _find_number_input(at, "Glucose").set_value(0.0)
    at = _submit_form(at)

    assert not at.exception
    assert not at.error

    info_messages = [item.value for item in at.info]
    assert any("Glucose" in text and "missing measurements" in text for text in info_messages)

    breakdown = at.dataframe[0].value
    glucose_row = breakdown.loc[breakdown["Feature"] == "Glucose"].iloc[0]
    assert glucose_row["Entered value"] == "0"
    assert "imputed from 0" in str(glucose_row["Model value (after imputation)"])


def test_missing_metrics_shows_friendly_warning_without_crashing(isolated_app):
    app_file, _, metrics_path = isolated_app
    metrics_path.unlink()

    at = AppTest.from_file(str(app_file), default_timeout=10).run()
    assert not at.exception
    assert not at.error

    warnings = [item.value for item in at.warning]
    assert any("Global SHAP feature importance is unavailable" in text for text in warnings)

    at = _submit_form(at)
    assert not at.exception
    assert any(item.label == "Model-estimated score" for item in at.metric)


def test_bundle_without_shap_background_still_predicts(isolated_app):
    app_file, model_path, _ = isolated_app
    bundle = joblib.load(model_path)
    bundle.pop("shap_background", None)
    joblib.dump(bundle, model_path)

    at = AppTest.from_file(str(app_file), default_timeout=10).run()
    at = _submit_form(at)

    assert not at.exception
    assert not at.error

    metric_labels = [item.label for item in at.metric]
    assert "Model-estimated score" in metric_labels
    markdown_texts = [item.value for item in at.markdown]
    assert any("The model's threshold-based class is" in text for text in markdown_texts)

    warnings = [item.value for item in at.warning]
    assert any("Individual SHAP explanation is unavailable" in text for text in warnings)


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"global_feature_importance": [{"feature": "", "mean_abs_shap": 0.1}], "global_importance_evaluation_rows": 6},
        {"global_feature_importance": [{"feature": "Glucose", "mean_abs_shap": -0.2}], "global_importance_evaluation_rows": 6},
        {"global_feature_importance": [{"feature": "Glucose", "mean_abs_shap": 0.1}], "global_importance_evaluation_rows": "bad"},
    ],
)
def test_invalid_global_importance_shows_friendly_warning(isolated_app, bad_payload):
    app_file, _, metrics_path = isolated_app
    metrics_path.write_text(json.dumps(bad_payload), encoding="utf-8")

    at = AppTest.from_file(str(app_file), default_timeout=10).run()
    assert not at.exception
    assert not at.error

    warnings = [item.value for item in at.warning]
    assert any("Global SHAP feature importance is unavailable" in text for text in warnings)

    at = _submit_form(at)
    assert not at.exception
    assert any(item.label == "Model-estimated score" for item in at.metric)


def test_app_uses_centralized_predict_risk(isolated_app, monkeypatch):
    app_file, model_path, _ = isolated_app
    calls: list[tuple[dict[str, object], dict[str, float]]] = []
    real_predict_risk = inference.predict_risk

    def _spy_predict_risk(bundle, values):
        calls.append((dict(bundle), dict(values)))
        return real_predict_risk(bundle, values)

    monkeypatch.setattr(inference, "predict_risk", _spy_predict_risk)

    at = AppTest.from_file(str(app_file), default_timeout=10).run()
    at = _submit_form(at)

    assert not at.exception
    assert not at.error
    assert len(calls) == 1

    called_bundle, called_values = calls[0]
    expected_prob, expected_pred = real_predict_risk(joblib.load(model_path), called_values)
    assert list(called_values.keys()) == FEATURE_COLUMNS
    assert called_bundle["feature_columns"] == FEATURE_COLUMNS

    metric_labels = {item.label: item.value for item in at.metric}
    assert metric_labels["Model-estimated score"] == f"{expected_prob:.1%}"
    markdown_texts = [item.value for item in at.markdown]
    assert any(
        f"The model's threshold-based class is **{expected_pred}**." in text
        for text in markdown_texts
    )


@pytest.mark.parametrize(
    "mismatched_columns",
    [
        list(reversed(FEATURE_COLUMNS)),
        FEATURE_COLUMNS[:-1],
        FEATURE_COLUMNS[:-1] + ["UnexpectedFeature"],
        FEATURE_COLUMNS + ["ExtraFeature"],
        [
            FEATURE_COLUMNS[0],
            FEATURE_COLUMNS[5],
            *FEATURE_COLUMNS[2:5],
            FEATURE_COLUMNS[1],
            *FEATURE_COLUMNS[6:],
        ],
    ],
)
def test_mismatched_bundle_feature_schema_shows_error_and_stops(isolated_app, mismatched_columns):
    app_file, model_path, _ = isolated_app
    bundle = joblib.load(model_path)
    bundle["feature_columns"] = mismatched_columns
    joblib.dump(bundle, model_path)

    at = AppTest.from_file(str(app_file), default_timeout=10).run()
    assert not at.exception
    errors = [item.value for item in at.error]
    assert any("feature schema does not match the form inputs" in text for text in errors)
    assert not at.button


def test_invalid_predict_risk_output_shows_friendly_error(isolated_app, monkeypatch):
    app_file, _, _ = isolated_app

    def _failing_predict_risk(bundle, values):
        raise ValueError("Invalid class-1 probability from predict_proba()")

    monkeypatch.setattr(inference, "predict_risk", _failing_predict_risk)

    at = AppTest.from_file(str(app_file), default_timeout=10).run()
    at = _submit_form(at)

    assert not at.exception
    errors = [item.value for item in at.error]
    assert any("Could not compute model prediction" in text for text in errors)


def test_app_source_uses_clean_utf8_without_mojibake():
    source = APP_SOURCE.read_text(encoding="utf-8")

    for bad_sequence in ("\u00f0\u0178", "\u00e2\u20ac\u201d", "\u00c3"):
        assert bad_sequence not in source

    assert "\u2014" in source
    assert "For education only \u2014 not a diagnosis or medical advice." in source
