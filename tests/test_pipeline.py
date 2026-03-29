"""End-to-end integration test for the full pipeline."""

import numpy as np
import pytest

from src.data_loader import generate_synthetic_dataset
from src.evaluate import evaluate_all_models
from src.feature_engineering import add_derived_features, select_top_features
from src.models import get_models
from src.preprocessing import preprocess
from src.train import train_all_models


class TestFullPipeline:
    def test_end_to_end(self):
        """Run the full pipeline on a small dataset and verify outputs."""
        # 1. Generate data
        df = generate_synthetic_dataset(n_samples=300, seed=42)
        assert len(df) == 300

        # 2. Feature engineering
        df = add_derived_features(df)
        assert "sleep_deficit" in df.columns

        # 3. Preprocess
        data = preprocess(df, test_size=0.2, seed=42)
        assert not np.isnan(data.X_train).any()

        # 4. Feature selection
        selected, mask = select_top_features(
            data.X_train, data.y_train, data.feature_names, k=10
        )
        X_train = data.X_train[:, mask]
        X_test = data.X_test[:, mask]
        assert X_train.shape[1] == len(selected)

        # 5. Train
        models = get_models(seed=42)
        fitted, cv_results = train_all_models(
            models, X_train, data.y_train, cv_folds=3, seed=42
        )
        assert len(fitted) == 6
        assert all(name in cv_results for name in fitted)

        # 6. Evaluate
        class_names = list(data.label_encoder.classes_)
        all_metrics = evaluate_all_models(fitted, X_test, data.y_test, class_names)
        assert len(all_metrics) == 6

        # Every model should beat random (>33% for 3-class)
        for name, m in all_metrics.items():
            assert m["accuracy"] > 0.33, f"{name} accuracy below random chance"
