"""Tests for the preprocessing pipeline."""

import numpy as np
import pytest

from src.data_loader import generate_synthetic_dataset
from src.feature_engineering import add_derived_features
from src.preprocessing import ProcessedData, preprocess


@pytest.fixture
def raw_df():
    df = generate_synthetic_dataset(n_samples=300, seed=42)
    return add_derived_features(df)


class TestPreprocess:
    def test_returns_processed_data(self, raw_df):
        data = preprocess(raw_df, test_size=0.2, seed=42)
        assert isinstance(data, ProcessedData)

    def test_train_test_split_sizes(self, raw_df):
        data = preprocess(raw_df, test_size=0.2, seed=42)
        total = len(raw_df)
        assert data.X_test.shape[0] == pytest.approx(total * 0.2, abs=5)
        assert data.X_train.shape[0] == pytest.approx(total * 0.8, abs=5)

    def test_no_nan_after_preprocessing(self, raw_df):
        data = preprocess(raw_df, test_size=0.2, seed=42)
        assert not np.isnan(data.X_train).any()
        assert not np.isnan(data.X_test).any()

    def test_feature_names_match_columns(self, raw_df):
        data = preprocess(raw_df, test_size=0.2, seed=42)
        assert len(data.feature_names) == data.X_train.shape[1]

    def test_labels_are_encoded(self, raw_df):
        data = preprocess(raw_df, test_size=0.2, seed=42)
        unique_labels = set(np.unique(data.y_train))
        assert unique_labels.issubset({0, 1, 2})

    def test_label_encoder_invertible(self, raw_df):
        data = preprocess(raw_df, test_size=0.2, seed=42)
        decoded = data.label_encoder.inverse_transform([0, 1, 2])
        assert set(decoded) == {"High", "Low", "Medium"}

    def test_stratified_split(self, raw_df):
        data = preprocess(raw_df, test_size=0.2, seed=42)
        train_dist = np.bincount(data.y_train) / len(data.y_train)
        test_dist = np.bincount(data.y_test) / len(data.y_test)
        np.testing.assert_allclose(train_dist, test_dist, atol=0.05)
