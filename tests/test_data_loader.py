"""Tests for data loading and synthetic data generation."""

import pandas as pd
import pytest

from src.data_loader import SYNTHETIC_FEATURE_COLUMNS as FEATURE_COLUMNS
from src.data_loader import TARGET_COLUMN, generate_synthetic_dataset


class TestGenerateSyntheticDataset:
    def test_returns_dataframe(self):
        df = generate_synthetic_dataset(n_samples=100, seed=0)
        assert isinstance(df, pd.DataFrame)

    def test_correct_row_count(self):
        df = generate_synthetic_dataset(n_samples=200, seed=0)
        assert len(df) == 200

    def test_has_all_columns(self):
        df = generate_synthetic_dataset(n_samples=100, seed=0)
        for col in FEATURE_COLUMNS:
            assert col in df.columns, f"Missing column: {col}"
        assert TARGET_COLUMN in df.columns

    def test_target_has_three_classes(self):
        df = generate_synthetic_dataset(n_samples=500, seed=0)
        assert set(df[TARGET_COLUMN].dropna()) == {"Low", "Medium", "High"}

    def test_contains_missing_values(self):
        df = generate_synthetic_dataset(n_samples=1000, seed=0)
        assert df.drop(columns=[TARGET_COLUMN]).isnull().sum().sum() > 0

    def test_target_has_no_missing_values(self):
        df = generate_synthetic_dataset(n_samples=500, seed=0)
        assert df[TARGET_COLUMN].isnull().sum() == 0

    def test_reproducible_with_same_seed(self):
        df1 = generate_synthetic_dataset(n_samples=100, seed=99)
        df2 = generate_synthetic_dataset(n_samples=100, seed=99)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_with_different_seed(self):
        df1 = generate_synthetic_dataset(n_samples=100, seed=1)
        df2 = generate_synthetic_dataset(n_samples=100, seed=2)
        assert not df1.equals(df2)

    def test_numerical_ranges_reasonable(self):
        df = generate_synthetic_dataset(n_samples=1000, seed=0)
        assert df["sleep_duration"].dropna().between(3, 10).all()
        assert df["workload"].dropna().between(1, 10).all()
        assert df["exercise_frequency"].dropna().between(0, 7).all()
