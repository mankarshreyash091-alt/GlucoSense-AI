import numpy as np
import pandas as pd
import pytest

from src.explain import (
    MAX_BACKGROUND_SAMPLES,
    build_background_data,
    compute_global_importance,
    create_probability_explainer,
    explain_prediction,
)
from src.train import FEATURE_COLUMNS, ZERO_AS_MISSING, build_candidates


def _make_synthetic_split(n_rows: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "Pregnancies": rng.integers(0, 10, size=n_rows),
            "Glucose": rng.normal(125, 30, size=n_rows).clip(60, 220),
            "BloodPressure": rng.normal(72, 12, size=n_rows).clip(40, 120),
            "SkinThickness": rng.normal(26, 8, size=n_rows).clip(10, 60),
            "Insulin": rng.normal(110, 55, size=n_rows).clip(15, 400),
            "BMI": rng.normal(31, 6, size=n_rows).clip(18, 55),
            "DiabetesPedigreeFunction": rng.uniform(0.1, 1.5, size=n_rows),
            "Age": rng.integers(21, 70, size=n_rows),
        }
    )[FEATURE_COLUMNS]

    # Inject zeros into ZERO_AS_MISSING columns to mimic real missing measurements.
    X.iloc[::5, X.columns.get_loc("Insulin")] = 0.0
    X.iloc[::7, X.columns.get_loc("SkinThickness")] = 0.0
    X.iloc[0, X.columns.get_loc("Pregnancies")] = 0

    X[ZERO_AS_MISSING] = X[ZERO_AS_MISSING].replace(0, np.nan)
    score = 0.04 * (X["Glucose"] - 120) + 0.08 * (X["BMI"] - 30) + 0.03 * (X["Age"] - 35)
    y = pd.Series((score > 0).astype(int), name="Outcome")

    X_train = X.iloc[:60].reset_index(drop=True)
    y_train = y.iloc[:60].reset_index(drop=True)
    X_test = X.iloc[60:].reset_index(drop=True)
    return X_train, y_train, X_test


def test_build_background_data_caps_rows_preserves_order_and_removes_nans():
    X_train, y_train, _ = _make_synthetic_split(n_rows=90)
    pipeline = build_candidates()["Logistic Regression"]
    pipeline.fit(X_train, y_train)

    reversed_train = X_train[list(reversed(FEATURE_COLUMNS))]
    bg_one = build_background_data(pipeline, reversed_train, y_train=y_train, random_state=42)
    bg_two = build_background_data(pipeline, reversed_train, y_train=y_train, random_state=42)

    assert len(bg_one) == MAX_BACKGROUND_SAMPLES == 50
    assert list(bg_one.columns) == FEATURE_COLUMNS
    assert not bg_one.isna().any().any()
    pd.testing.assert_frame_equal(bg_one, bg_two)


def test_build_background_data_handles_small_training_sets():
    X_train, y_train, _ = _make_synthetic_split(n_rows=30)
    X_small = X_train.iloc[:15]
    y_small = y_train.iloc[:15]

    pipeline = build_candidates()["Logistic Regression"]
    pipeline.fit(X_small, y_small)

    background = build_background_data(pipeline, X_small, y_train=y_small)
    assert len(background) == 15
    assert list(background.columns) == FEATURE_COLUMNS
    assert not background.isna().any().any()


@pytest.mark.parametrize(
    "model_name",
    ["Logistic Regression", "Support Vector Machine", "Random Forest"],
)
def test_explain_prediction_shape_finite_and_additivity(model_name):
    X_train, y_train, X_test = _make_synthetic_split(n_rows=80)
    pipeline = build_candidates()[model_name]
    pipeline.fit(X_train, y_train)

    background = build_background_data(pipeline, X_train, y_train=y_train, max_samples=25)
    sample = X_test.iloc[[0]]

    explanation = explain_prediction(pipeline, background, sample, FEATURE_COLUMNS)

    assert set(explanation.keys()) == {
        "base_value",
        "shap_values",
        "feature_columns",
        "feature_values",
        "predicted_probability",
    }
    assert explanation["feature_columns"] == FEATURE_COLUMNS
    assert list(explanation["feature_values"].keys()) == FEATURE_COLUMNS

    shap_values = np.asarray(explanation["shap_values"], dtype=float)
    base_value = float(explanation["base_value"])
    predicted_prob = float(explanation["predicted_probability"])

    assert shap_values.shape == (len(FEATURE_COLUMNS),)
    assert np.all(np.isfinite(shap_values))
    assert np.isfinite(base_value)
    assert 0.0 <= predicted_prob <= 1.0

    expected_prob = float(pipeline.predict_proba(sample)[0, 1])
    assert predicted_prob == pytest.approx(expected_prob, abs=1e-9)
    assert base_value + float(np.sum(shap_values)) == pytest.approx(expected_prob, abs=1e-4)


def test_explain_prediction_handles_zero_as_missing_consistently():
    X_train, y_train, _ = _make_synthetic_split(n_rows=80)
    pipeline = build_candidates()["Logistic Regression"]
    pipeline.fit(X_train, y_train)

    background = build_background_data(pipeline, X_train, y_train=y_train, max_samples=30)

    zero_sample = pd.DataFrame(
        [
            {
                "Pregnancies": 0,
                "Glucose": 0.0,
                "BloodPressure": 0.0,
                "SkinThickness": 0.0,
                "Insulin": 0.0,
                "BMI": 0.0,
                "DiabetesPedigreeFunction": 0.5,
                "Age": 34,
            }
        ],
        columns=FEATURE_COLUMNS,
    )
    nan_sample = zero_sample.copy()
    nan_sample[ZERO_AS_MISSING] = np.nan

    zero_exp = explain_prediction(pipeline, background, zero_sample, FEATURE_COLUMNS)
    nan_exp = explain_prediction(pipeline, background, nan_sample, FEATURE_COLUMNS)

    assert np.all(np.isfinite(zero_exp["shap_values"]))
    assert zero_exp["feature_values"]["Pregnancies"] == 0.0
    for column in ZERO_AS_MISSING:
        assert zero_exp["feature_values"][column] != 0.0

    assert zero_exp["predicted_probability"] == pytest.approx(nan_exp["predicted_probability"], abs=1e-9)
    assert zero_exp["shap_values"] == pytest.approx(nan_exp["shap_values"], abs=1e-6)


def test_compute_global_importance_contains_all_features_and_is_sorted_descending():
    X_train, y_train, X_test = _make_synthetic_split(n_rows=80)
    pipeline = build_candidates()["Logistic Regression"]
    pipeline.fit(X_train, y_train)

    background = build_background_data(pipeline, X_train, y_train=y_train, max_samples=30)
    importance = compute_global_importance(pipeline, background, X_test.iloc[:10], FEATURE_COLUMNS)

    assert len(importance) == len(FEATURE_COLUMNS)
    assert {item["feature"] for item in importance} == set(FEATURE_COLUMNS)

    scores = [float(item["mean_abs_shap"]) for item in importance]
    assert all(np.isfinite(score) and score >= 0.0 for score in scores)
    assert scores == sorted(scores, reverse=True)


def test_create_probability_explainer_returns_class1_probabilities():
    X_train, y_train, X_test = _make_synthetic_split(n_rows=80)
    pipeline = build_candidates()["Random Forest"]
    pipeline.fit(X_train, y_train)

    background = build_background_data(pipeline, X_train, y_train=y_train, max_samples=20)
    explainer = create_probability_explainer(pipeline, background, FEATURE_COLUMNS)

    imputed_test = pd.DataFrame(
        pipeline.named_steps["imputer"].transform(X_test.iloc[:2]),
        columns=FEATURE_COLUMNS,
    )
    explanation = explainer(imputed_test)

    assert explanation.values.shape == (2, len(FEATURE_COLUMNS))
    reconstructed = explanation.base_values + np.sum(explanation.values, axis=1)
    expected = pipeline.predict_proba(X_test.iloc[:2])[:, 1]
    assert reconstructed == pytest.approx(expected, abs=1e-4)


def test_explain_prediction_rejects_invalid_probabilities():
    X_train, y_train, X_test = _make_synthetic_split(n_rows=80)
    pipeline = build_candidates()["Logistic Regression"]
    pipeline.fit(X_train, y_train)
    background = build_background_data(pipeline, X_train, y_train=y_train, max_samples=15)

    class _BadProbPipeline:
        named_steps = pipeline.named_steps

        def predict_proba(self, frame):
            return np.tile([0.2, 1.5], (len(frame), 1))

    with pytest.raises(ValueError, match="Invalid predicted probability"):
        explain_prediction(_BadProbPipeline(), background, X_test.iloc[[0]], FEATURE_COLUMNS)


def test_explain_prediction_rejects_non_finite_shap_values(monkeypatch):
    X_train, y_train, X_test = _make_synthetic_split(n_rows=80)
    pipeline = build_candidates()["Logistic Regression"]
    pipeline.fit(X_train, y_train)
    background = build_background_data(pipeline, X_train, y_train=y_train, max_samples=15)

    class _FakeExplanation:
        base_values = np.array([0.5])
        values = np.array([[np.nan] + [0.0] * (len(FEATURE_COLUMNS) - 1)])

    monkeypatch.setattr(
        "src.explain.create_probability_explainer",
        lambda *args, **kwargs: (lambda frame: _FakeExplanation()),
    )

    with pytest.raises(ValueError, match="non-finite"):
        explain_prediction(pipeline, background, X_test.iloc[[0]], FEATURE_COLUMNS)
