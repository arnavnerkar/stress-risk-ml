"""Tests for model evaluation."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.evaluate import evaluate_all_models, evaluate_model


@pytest.fixture
def fitted_model_and_data():
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(200, 5))
    y_train = (X_train[:, 0] > 0).astype(int)
    X_test = rng.normal(size=(50, 5))
    y_test = (X_test[:, 0] > 0).astype(int)

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test


class TestEvaluateModel:
    def test_returns_expected_keys(self, fitted_model_and_data):
        model, X_test, y_test = fitted_model_and_data
        metrics = evaluate_model(model, X_test, y_test)
        for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro",
                     "confusion_matrix", "classification_report"]:
            assert key in metrics

    def test_metrics_in_valid_range(self, fitted_model_and_data):
        model, X_test, y_test = fitted_model_and_data
        metrics = evaluate_model(model, X_test, y_test)
        for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
            assert 0.0 <= metrics[key] <= 1.0

    def test_confusion_matrix_shape(self, fitted_model_and_data):
        model, X_test, y_test = fitted_model_and_data
        metrics = evaluate_model(model, X_test, y_test)
        cm = metrics["confusion_matrix"]
        assert len(cm) == 2  # binary classification
        assert len(cm[0]) == 2


class TestEvaluateAllModels:
    def test_evaluates_multiple_models(self, fitted_model_and_data):
        model, X_test, y_test = fitted_model_and_data
        models = {"Model A": model, "Model B": model}
        results = evaluate_all_models(models, X_test, y_test)
        assert "Model A" in results
        assert "Model B" in results
