import pandas as pd
import pytest

from src.train import FEATURE_COLUMNS, TARGET_COLUMN, build_candidates, load_dataset


def test_expected_feature_schema():
    assert len(FEATURE_COLUMNS) == 8
    assert TARGET_COLUMN == "Outcome"


def test_candidate_models_include_preprocessing():
    candidates = build_candidates()
    assert {"Logistic Regression", "Support Vector Machine", "Random Forest"} == set(candidates)
    for pipeline in candidates.values():
        assert "imputer" in pipeline.named_steps
        assert "scaler" in pipeline.named_steps
        assert "model" in pipeline.named_steps


def test_load_dataset_rejects_missing_columns(tmp_path):
    path = tmp_path / "incomplete.csv"
    pd.DataFrame({"Outcome": [0, 1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)
