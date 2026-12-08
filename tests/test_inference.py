import joblib
import numpy as np
import pandas as pd
import pytest

from src.inference import load_model_bundle, predict_risk, prepare_sample
from src.train import FEATURE_COLUMNS, TARGET_COLUMN, ZERO_AS_MISSING, train


class _DummyEstimator:
    def predict_proba(self, frame):
        return np.tile([0.3, 0.7], (len(frame), 1))


class _EstimatorWithoutProba:
    def predict(self, frame):
        return np.zeros(len(frame), dtype=int)


class _ConfigurableProbaEstimator:
    def __init__(self, output):
        self._output = output

    def predict_proba(self, frame):
        return self._output


def _valid_inputs() -> dict[str, float]:
    return {
        "Pregnancies": 1,
        "Glucose": 120.0,
        "BloodPressure": 70.0,
        "SkinThickness": 20.0,
        "Insulin": 80.0,
        "BMI": 25.0,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 30,
    }


def _valid_bundle() -> dict[str, object]:
    return {
        "model": _DummyEstimator(),
        "model_name": "Dummy Model",
        "feature_columns": list(FEATURE_COLUMNS),
        "threshold": 0.5,
    }


def _write_synthetic_dataset(path) -> None:
    rows = []
    for idx in range(20):
        positive = idx % 2 == 1
        rows.append(
            {
                "Pregnancies": 6 if positive else 1,
                "Glucose": 165 if positive else 90,
                "BloodPressure": 82 if positive else 66,
                "SkinThickness": 32 if positive else 20,
                "Insulin": 0 if idx % 4 == 0 else (180 if positive else 75),
                "BMI": 35.0 if positive else 24.0,
                "DiabetesPedigreeFunction": 0.85 if positive else 0.25,
                "Age": 48 if positive else 25,
                TARGET_COLUMN: 1 if positive else 0,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_prepare_sample_replaces_clinical_zeros_and_preserves_order():
    reversed_inputs = {
        "Age": 35,
        "DiabetesPedigreeFunction": 0.45,
        "BMI": 0.0,
        "Insulin": 0.0,
        "SkinThickness": 0.0,
        "BloodPressure": 0.0,
        "Glucose": 0.0,
        "Pregnancies": 0,
    }

    sample = prepare_sample(reversed_inputs, FEATURE_COLUMNS)

    assert list(sample.columns) == FEATURE_COLUMNS
    assert len(sample) == 1
    assert sample.loc[0, "Pregnancies"] == 0
    assert sample.loc[0, "DiabetesPedigreeFunction"] == 0.45
    assert sample.loc[0, "Age"] == 35
    for column in ZERO_AS_MISSING:
        assert pd.isna(sample.loc[0, column])


def test_prepare_sample_rejects_missing_feature_values():
    incomplete = {col: 1.0 for col in FEATURE_COLUMNS[:-1]}
    with pytest.raises(ValueError, match="missing required features"):
        prepare_sample(incomplete, FEATURE_COLUMNS)


def test_prepare_sample_rejects_duplicate_feature_columns():
    with pytest.raises(ValueError, match="duplicate"):
        prepare_sample(_valid_inputs(), ["Glucose", "BMI", "Glucose"])


@pytest.mark.parametrize(
    "bad_value",
    [
        "120",
        None,
        True,
        False,
        float("nan"),
        np.nan,
        float("inf"),
        float("-inf"),
        complex(1, 2),
    ],
)
def test_prepare_sample_rejects_non_numeric_and_non_finite_values(bad_value):
    inputs = _valid_inputs()
    inputs["Glucose"] = bad_value
    with pytest.raises(ValueError, match="Glucose"):
        prepare_sample(inputs, FEATURE_COLUMNS)


def test_load_model_bundle_raises_when_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model bundle not found"):
        load_model_bundle(tmp_path / "missing.joblib")


def test_load_model_bundle_rejects_non_dict(tmp_path):
    path = tmp_path / "not_a_dict.joblib"
    joblib.dump("invalid", path)
    with pytest.raises(ValueError, match="expected a dict"):
        load_model_bundle(path)


def test_load_model_bundle_rejects_missing_keys(tmp_path):
    path = tmp_path / "missing_keys.joblib"
    bundle = _valid_bundle()
    del bundle["threshold"]
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="Missing required keys"):
        load_model_bundle(path)


def test_load_model_bundle_rejects_model_without_predict_proba(tmp_path):
    path = tmp_path / "no_proba.joblib"
    bundle = _valid_bundle()
    bundle["model"] = _EstimatorWithoutProba()
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="predict_proba"):
        load_model_bundle(path)


@pytest.mark.parametrize(
    "bad_model_name",
    [
        "",
        "   ",
        None,
        123,
        ["Logistic Regression"],
    ],
)
def test_load_model_bundle_rejects_invalid_model_name(tmp_path, bad_model_name):
    path = tmp_path / "bad_model_name.joblib"
    bundle = _valid_bundle()
    bundle["model_name"] = bad_model_name
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="model_name"):
        load_model_bundle(path)


@pytest.mark.parametrize(
    "bad_columns",
    [
        [],
        tuple(FEATURE_COLUMNS),
        "Glucose",
        ["Glucose", ""],
        ["Glucose", 123],
        ["Glucose", "BMI", "Glucose"],
    ],
)
def test_load_model_bundle_rejects_invalid_feature_columns(tmp_path, bad_columns):
    path = tmp_path / "bad_columns.joblib"
    bundle = _valid_bundle()
    bundle["feature_columns"] = bad_columns
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="feature_columns"):
        load_model_bundle(path)


@pytest.mark.parametrize(
    "bad_threshold",
    [
        "0.5",
        None,
        True,
        -0.1,
        1.1,
        float("nan"),
    ],
)
def test_load_model_bundle_rejects_invalid_threshold(tmp_path, bad_threshold):
    path = tmp_path / "bad_threshold.joblib"
    bundle = _valid_bundle()
    bundle["threshold"] = bad_threshold
    joblib.dump(bundle, path)
    with pytest.raises(ValueError, match="threshold"):
        load_model_bundle(path)


def test_end_to_end_train_bundle_loads_and_predicts_with_zero_imputation(tmp_path):
    csv_path = tmp_path / "synthetic_diabetes.csv"
    _write_synthetic_dataset(csv_path)

    output_dir = tmp_path / "artifacts"
    train(str(csv_path), output_dir=str(output_dir))

    bundle = load_model_bundle(output_dir / "glucosense_model.joblib")
    assert bundle["feature_columns"] == FEATURE_COLUMNS
    assert 0.0 <= float(bundle["threshold"]) <= 1.0

    normal_input = _valid_inputs()
    prob, pred = predict_risk(bundle, normal_input)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0
    assert pred in (0, 1)

    zero_clinical_input = dict(normal_input, Glucose=0.0, Insulin=0.0, BMI=0.0)
    nan_clinical_row = pd.DataFrame(
        [dict(normal_input, Glucose=np.nan, Insulin=np.nan, BMI=np.nan)],
        columns=FEATURE_COLUMNS,
    )

    zero_prob, zero_pred = predict_risk(bundle, zero_clinical_input)
    nan_prob = float(bundle["model"].predict_proba(nan_clinical_row)[0, 1])
    nan_pred = int(nan_prob >= float(bundle["threshold"]))

    assert 0.0 <= zero_prob <= 1.0
    assert zero_pred in (0, 1)
    assert zero_prob == pytest.approx(nan_prob)
    assert zero_pred == nan_pred


@pytest.mark.parametrize(
    "bad_output",
    [
        np.array([0.3, 0.7]),
        np.array([[0.7]]),
        np.array([[0.2, 0.3, 0.5]]),
        np.tile([0.3, 0.7], (2, 1)),
        None,
    ],
)
def test_predict_risk_rejects_malformed_prediction_shape(bad_output):
    bundle = _valid_bundle()
    bundle["model"] = _ConfigurableProbaEstimator(bad_output)
    with pytest.raises(ValueError, match="prediction shape"):
        predict_risk(bundle, _valid_inputs())


@pytest.mark.parametrize(
    "bad_output",
    [
        np.array([[0.5, -0.01]]),
        np.array([[0.5, 1.01]]),
        np.array([[0.5, float("nan")]]),
        np.array([[0.5, float("inf")]]),
        np.array([[0.5, float("-inf")]]),
        np.array([[False, True]]),
        np.array([[0.5, "0.7"]], dtype=object),
        np.array([[0.5, None]], dtype=object),
    ],
)
def test_predict_risk_rejects_invalid_model_probabilities(bad_output):
    bundle = _valid_bundle()
    bundle["model"] = _ConfigurableProbaEstimator(bad_output)
    with pytest.raises(ValueError, match="class-1 probability"):
        predict_risk(bundle, _valid_inputs())
