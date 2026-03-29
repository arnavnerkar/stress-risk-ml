"""Tests for feature engineering."""

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import add_derived_features, select_top_features


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "sleep_duration": [7.0, 4.0, 9.0, 6.0],
        "screen_time": [5.0, 10.0, 2.0, 8.0],
        "workload": [3.0, 9.0, 2.0, 7.0],
        "social_interaction": [6.0, 1.0, 10.0, 3.0],
        "exercise_frequency": [5.0, 0.0, 4.0, 1.0],
        "caffeine_intake": [1.0, 4.0, 0.0, 3.0],
        "mental_fatigue_score": [3.0, 8.0, 2.0, 6.0],
        "mood_score": [7.0, 3.0, 8.0, 4.0],
        "age": [25.0, 40.0, 55.0, 30.0],
        "gender": ["Male", "Female", "Male", "Non-binary"],
        "occupation": ["Student", "Professional", "Retired", "Healthcare"],
        "stress_level": ["Low", "High", "Low", "Medium"],
    })


class TestAddDerivedFeatures:
    def test_adds_expected_columns(self, sample_df):
        result = add_derived_features(sample_df)
        expected_new = [
            "sleep_deficit", "is_sleep_deprived", "screen_sleep_ratio",
            "activity_score", "fatigue_mood_gap", "workload_sleep_interaction",
        ]
        for col in expected_new:
            assert col in result.columns, f"Missing derived column: {col}"

    def test_does_not_modify_original(self, sample_df):
        original_cols = list(sample_df.columns)
        add_derived_features(sample_df)
        assert list(sample_df.columns) == original_cols

    def test_sleep_deficit_calculation(self, sample_df):
        result = add_derived_features(sample_df)
        # sleep=7 -> deficit=1, sleep=4 -> deficit=4, sleep=9 -> deficit=0
        expected = [1.0, 4.0, 0.0, 2.0]
        np.testing.assert_array_almost_equal(result["sleep_deficit"].values, expected)

    def test_is_sleep_deprived_binary(self, sample_df):
        result = add_derived_features(sample_df)
        assert set(result["is_sleep_deprived"].unique()).issubset({0.0, 1.0})
        # Only sleep=4.0 is below 5
        assert result["is_sleep_deprived"].iloc[1] == 1.0
        assert result["is_sleep_deprived"].iloc[0] == 0.0

    def test_fatigue_mood_gap(self, sample_df):
        result = add_derived_features(sample_df)
        expected = [3.0 - 7.0, 8.0 - 3.0, 2.0 - 8.0, 6.0 - 4.0]
        np.testing.assert_array_almost_equal(result["fatigue_mood_gap"].values, expected)


class TestSelectTopFeatures:
    def test_selects_correct_count(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(200, 10))
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        names = [f"f{i}" for i in range(10)]
        selected, mask = select_top_features(X, y, names, k=5)
        assert len(selected) == 5
        assert mask.sum() == 5

    def test_k_capped_at_feature_count(self):
        X = np.random.default_rng(0).normal(size=(100, 3))
        y = np.array([0, 1, 2] * 33 + [0])
        names = ["a", "b", "c"]
        selected, mask = select_top_features(X, y, names, k=100)
        assert len(selected) == 3
