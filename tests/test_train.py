"""Tests for model training and hyperparameter tuning."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.models import get_models, get_param_grids
from src.train import cross_validate_model, train_model, tune_hyperparameters


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    return X, y


class TestTrainModel:
    def test_model_is_fitted(self, toy_data):
        X, y = toy_data
        model = DecisionTreeClassifier(random_state=42)
        fitted = train_model(model, X, y)
        preds = fitted.predict(X)
        assert len(preds) == len(y)

    def test_returns_same_instance(self, toy_data):
        X, y = toy_data
        model = DecisionTreeClassifier(random_state=42)
        fitted = train_model(model, X, y)
        assert fitted is model


class TestCrossValidateModel:
    def test_returns_expected_keys(self, toy_data):
        X, y = toy_data
        model = DecisionTreeClassifier(random_state=42)
        results = cross_validate_model(model, X, y, cv_folds=3, seed=42)
        for key in ["test_accuracy", "test_precision", "test_recall", "test_f1"]:
            assert key in results

    def test_scores_are_reasonable(self, toy_data):
        X, y = toy_data
        model = DecisionTreeClassifier(random_state=42)
        results = cross_validate_model(model, X, y, cv_folds=3, seed=42)
        assert results["test_accuracy"].mean() > 0.5  # better than random


class TestTuneHyperparameters:
    def test_returns_fitted_model(self, toy_data):
        X, y = toy_data
        model = DecisionTreeClassifier(random_state=42)
        grid = {"max_depth": [2, 5, 10], "min_samples_leaf": [1, 5]}
        best = tune_hyperparameters(model, grid, X, y, cv_folds=3, n_iter=4, seed=42)
        preds = best.predict(X)
        assert len(preds) == len(y)

    def test_best_params_from_grid(self, toy_data):
        X, y = toy_data
        model = DecisionTreeClassifier(random_state=42)
        grid = {"max_depth": [2, 5], "min_samples_leaf": [1, 5]}
        best = tune_hyperparameters(model, grid, X, y, cv_folds=3, n_iter=4, seed=42)
        assert best.max_depth in [2, 5]
        assert best.min_samples_leaf in [1, 5]
