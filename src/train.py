"""Model training with cross-validation and hyperparameter tuning."""

import logging
import time
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate

logger = logging.getLogger("stress_risk_ml")


def train_model(model: Any, X_train: np.ndarray, y_train: np.ndarray) -> Any:
    """Fit a single model on the training data.

    Args:
        model: Unfitted sklearn estimator.
        X_train: Training feature matrix.
        y_train: Training labels.

    Returns:
        Fitted estimator.
    """
    name = type(model).__name__
    logger.info("Training %s ...", name)
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    logger.info("Trained %s in %.2fs", name, elapsed)
    return model


def cross_validate_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int = 5,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run stratified k-fold cross-validation for a model.

    Args:
        model: Unfitted sklearn estimator (will be cloned internally).
        X: Full training feature matrix.
        y: Full training labels.
        cv_folds: Number of folds.
        seed: Random seed for fold splitting.

    Returns:
        Dictionary of metric name -> array of per-fold scores.
    """
    name = type(model).__name__
    logger.info("Cross-validating %s with %d folds", name, cv_folds)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision_macro",
        "recall": "recall_macro",
        "f1": "f1_macro",
    }

    results = cross_validate(
        clone(model), X, y, cv=cv, scoring=scoring, return_train_score=False
    )
    for metric in scoring:
        key = f"test_{metric}"
        scores = results[key]
        logger.info(
            "  %s CV %s: %.4f (+/- %.4f)", name, metric, scores.mean(), scores.std()
        )
    return results


def tune_hyperparameters(
    model: Any,
    param_grid: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = 5,
    n_iter: int = 30,
    seed: int = 42,
) -> Any:
    """Tune a model using RandomizedSearchCV optimizing for recall.

    Args:
        model: Unfitted sklearn estimator.
        param_grid: Parameter distributions for RandomizedSearchCV.
        X_train: Training feature matrix.
        y_train: Training labels.
        cv_folds: Number of CV folds for tuning.
        n_iter: Number of random parameter combinations to try.
        seed: Random seed.

    Returns:
        Best estimator found by the search.
    """
    name = type(model).__name__
    logger.info("Tuning %s (%d iterations) ...", name, n_iter)
    start = time.time()

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    # Limit n_iter to the actual search space size to avoid warnings
    from itertools import product

    space_size = 1
    for values in param_grid.values():
        space_size *= len(values) if hasattr(values, "__len__") else 10
    effective_iter = min(n_iter, space_size)

    search = RandomizedSearchCV(
        clone(model),
        param_distributions=param_grid,
        n_iter=effective_iter,
        cv=cv,
        scoring="recall_macro",
        random_state=seed,
        n_jobs=-1,
        error_score="raise",
    )
    search.fit(X_train, y_train)

    elapsed = time.time() - start
    logger.info(
        "  %s best recall: %.4f | params: %s (%.2fs)",
        name,
        search.best_score_,
        search.best_params_,
        elapsed,
    )
    return search.best_estimator_


def train_all_models(
    models: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    cv_folds: int = 5,
    seed: int = 42,
    param_grids: dict[str, dict] | None = None,
    tune: bool = False,
    tuning_iter: int = 30,
) -> tuple[dict[str, Any], dict[str, dict]]:
    """Train all models, optionally tuning hyperparameters first.

    Args:
        models: Dict of model name -> unfitted estimator.
        X_train: Training features.
        y_train: Training labels.
        cv_folds: Number of CV folds.
        seed: Random seed.
        param_grids: Optional dict of model name -> param grid for tuning.
        tune: Whether to run hyperparameter tuning.
        tuning_iter: Number of RandomizedSearchCV iterations.

    Returns:
        Tuple of (fitted_models dict, cv_results dict).
    """
    fitted = {}
    cv_results = {}

    for name, model in models.items():
        # Hyperparameter tuning (if enabled and grid available)
        if tune and param_grids and name in param_grids:
            best_model = tune_hyperparameters(
                model,
                param_grids[name],
                X_train,
                y_train,
                cv_folds=cv_folds,
                n_iter=tuning_iter,
                seed=seed,
            )
        else:
            best_model = clone(model)

        # Cross-validate the (tuned) model
        cv_results[name] = cross_validate_model(
            best_model, X_train, y_train, cv_folds=cv_folds, seed=seed
        )

        # Final fit on full training set
        fitted[name] = train_model(clone(best_model), X_train, y_train)

    return fitted, cv_results
