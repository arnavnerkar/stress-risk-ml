"""Model evaluation: metrics computation and visualization."""

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

logger = logging.getLogger("stress_risk_ml")


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str] | None = None,
) -> dict:
    """Compute evaluation metrics for a fitted model.

    Args:
        model: Fitted sklearn estimator.
        X_test: Test feature matrix.
        y_test: True labels.
        class_names: Optional list of class names for the report.

    Returns:
        Dictionary with accuracy, precision, recall, f1, confusion matrix,
        and full classification report.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, target_names=class_names, zero_division=0
        ),
    }
    return metrics


def evaluate_all_models(
    fitted_models: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str] | None = None,
) -> dict[str, dict]:
    """Evaluate every fitted model and return collected metrics.

    Args:
        fitted_models: Dict of model name -> fitted estimator.
        X_test: Test features.
        y_test: True labels.
        class_names: Target class names.

    Returns:
        Dict of model name -> metrics dict.
    """
    all_metrics = {}
    for name, model in fitted_models.items():
        logger.info("Evaluating %s on test set", name)
        all_metrics[name] = evaluate_model(model, X_test, y_test, class_names)
        logger.info(
            "  Accuracy: %.4f | F1: %.4f | Recall: %.4f",
            all_metrics[name]["accuracy"],
            all_metrics[name]["f1_macro"],
            all_metrics[name]["recall_macro"],
        )
    return all_metrics


def print_results(all_metrics: dict[str, dict]) -> str:
    """Log a formatted comparison table and identify the best model.

    Highlights recall as the priority metric for stress detection, since
    failing to identify a high-stress individual (false negative) carries
    greater risk than a false positive.

    Args:
        all_metrics: Dict of model name -> metrics dict.

    Returns:
        Name of the best model (by recall).
    """
    header = f"\n{'=' * 90}\nMODEL COMPARISON (Test Set)\n{'=' * 90}"
    col_header = f"{'Model':<28} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}"
    logger.info(header)
    logger.info(col_header)
    logger.info("-" * 90)

    best_model = None
    best_recall = -1.0

    for name, m in all_metrics.items():
        line = (
            f"{name:<28} {m['accuracy']:>10.4f} {m['precision_macro']:>10.4f} "
            f"{m['recall_macro']:>10.4f} {m['f1_macro']:>10.4f}"
        )
        logger.info(line)
        if m["recall_macro"] > best_recall:
            best_recall = m["recall_macro"]
            best_model = name

    logger.info("-" * 90)
    logger.info(
        "*** Best model by RECALL: %s (%.4f) ***",
        best_model,
        best_recall,
    )
    logger.info(
        "    Rationale: In stress risk screening, missing a truly stressed "
        "individual (false negative) is costlier than a false alarm."
    )

    # Detailed report for best model
    logger.info("\nClassification report for %s:\n%s",
                best_model, all_metrics[best_model]["classification_report"])

    return best_model


# ── Visualization helpers ────────────────────────────────────────────────────


def plot_correlation_heatmap(df: pd.DataFrame, save_path: Path) -> None:
    """Plot and save a Pearson correlation heatmap of numerical features.

    Args:
        df: Raw dataframe (numerical columns are auto-selected).
        save_path: Path to save the figure.
    """
    numerical = df.select_dtypes(include=["number"])
    corr = numerical.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved correlation heatmap to %s", save_path)


def plot_feature_importance(
    model: Any,
    feature_names: list[str],
    model_name: str,
    save_path: Path,
    top_n: int = 15,
) -> None:
    """Plot feature importance for tree-based models.

    Args:
        model: Fitted tree-based estimator with feature_importances_.
        feature_names: Feature names matching model input.
        model_name: Display name for the title.
        save_path: Output path.
        top_n: Show only the top N features.
    """
    if not hasattr(model, "feature_importances_"):
        logger.warning("%s has no feature_importances_ — skipping plot", model_name)
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        [feature_names[i] for i in reversed(indices)],
        importances[indices[::-1]],
        color="steelblue",
    )
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved feature importance plot to %s", save_path)


def plot_model_comparison(all_metrics: dict[str, dict], save_path: Path) -> None:
    """Bar chart comparing all models across accuracy, precision, recall, and F1.

    Args:
        all_metrics: Dict of model name -> metrics dict.
        save_path: Output path.
    """
    models = list(all_metrics.keys())
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Precision", "Recall", "F1"]

    x = np.arange(len(models))
    width = 0.18

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (key, label) in enumerate(zip(metric_keys, labels)):
        values = [all_metrics[m][key] for m in models]
        ax.bar(x + i * width, values, width, label=label)

    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Saved model comparison chart to %s", save_path)


def plot_confusion_matrices(
    fitted_models: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    save_path: Path,
) -> None:
    """Plot confusion matrices for all models in a single figure.

    Args:
        fitted_models: Dict of model name -> fitted estimator.
        X_test: Test features.
        y_test: True labels.
        class_names: Target class names.
        save_path: Output path.
    """
    n = len(fitted_models)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flat

    for idx, (name, model) in enumerate(fitted_models.items()):
        ax = axes[idx]
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=class_names, yticklabels=class_names,
        )
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("True")
        ax.set_xlabel("Predicted")

    # Hide unused subplots
    for idx in range(n, rows * cols):
        axes[idx].set_visible(False)

    fig.suptitle("Confusion Matrices", y=1.02)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrices to %s", save_path)


def plot_shap_summary(
    model: Any,
    X_test: np.ndarray,
    feature_names: list[str],
    model_name: str,
    save_path: Path,
) -> None:
    """Generate a SHAP summary plot for a model.

    Falls back gracefully if shap is not installed.

    Args:
        model: Fitted estimator.
        X_test: Test feature matrix.
        feature_names: Feature names.
        model_name: Display name.
        save_path: Output path.
    """
    try:
        import shap
    except ImportError:
        logger.warning("shap not installed — skipping SHAP plot for %s", model_name)
        return

    logger.info("Generating SHAP summary for %s ...", model_name)

    # Use a sample for speed
    sample_size = min(200, X_test.shape[0])
    X_sample = X_test[:sample_size]

    try:
        # Tree-based models get the fast TreeExplainer
        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        elif hasattr(model, "predict_proba"):
            # KernelExplainer for models like SVM, KNN, Logistic Regression
            background = shap.kmeans(X_sample, 50)
            explainer = shap.KernelExplainer(model.predict_proba, background)
            shap_values = explainer.shap_values(X_sample[:50])  # smaller sample for speed
            X_sample = X_sample[:50]
        else:
            logger.warning("No suitable SHAP explainer for %s — skipping", model_name)
            return
    except Exception as e:
        logger.warning("SHAP failed for %s: %s", model_name, e)
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    # For multi-class, shap_values is a list; take the "High" class (index may vary)
    if isinstance(shap_values, list):
        sv = shap_values[-1]  # last class = "High" (alphabetical: High, Low, Medium)
    elif shap_values.ndim == 3:
        sv = shap_values[:, :, -1]
    else:
        sv = shap_values

    shap.summary_plot(
        sv, X_sample, feature_names=feature_names, show=False, plot_size=None,
    )
    plt.title(f"SHAP Feature Impact — {model_name}")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close("all")
    logger.info("Saved SHAP summary to %s", save_path)


def plot_learning_curves(
    fitted_models: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    save_path: Path,
    cv_folds: int = 5,
    seed: int = 42,
    n_points: int = 8,
) -> None:
    """Plot learning curves (train vs. validation accuracy) for all models.

    Shows how training and validation scores change as the training set
    size grows. Useful for diagnosing overfitting (large gap between
    train and validation) vs. underfitting (both scores low).

    Args:
        fitted_models: Dict of model name -> fitted estimator.
        X_train: Full training feature matrix.
        y_train: Full training labels.
        save_path: Output path for the figure.
        cv_folds: Number of CV folds for scoring.
        seed: Random seed.
        n_points: Number of training set sizes to evaluate.
    """
    from sklearn.base import clone
    from sklearn.model_selection import learning_curve, StratifiedKFold

    n_models = len(fitted_models)
    cols = min(n_models, 3)
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if n_models == 1:
        axes = [axes]
    else:
        axes = list(axes.flat)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    train_sizes = np.linspace(0.1, 1.0, n_points)

    for idx, (name, model) in enumerate(fitted_models.items()):
        ax = axes[idx]
        logger.info("Computing learning curve for %s ...", name)

        sizes, train_scores, val_scores = learning_curve(
            clone(model),
            X_train,
            y_train,
            train_sizes=train_sizes,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            random_state=seed,
        )

        train_mean = train_scores.mean(axis=1)
        train_std = train_scores.std(axis=1)
        val_mean = val_scores.mean(axis=1)
        val_std = val_scores.std(axis=1)

        ax.fill_between(sizes, train_mean - train_std, train_mean + train_std,
                         alpha=0.15, color="steelblue")
        ax.fill_between(sizes, val_mean - val_std, val_mean + val_std,
                         alpha=0.15, color="darkorange")
        ax.plot(sizes, train_mean, "o-", color="steelblue", label="Training score")
        ax.plot(sizes, val_mean, "o-", color="darkorange", label="Validation score")

        # Annotate the gap (overfitting indicator)
        gap = train_mean[-1] - val_mean[-1]
        ax.set_title(f"{name}\n(gap = {gap:.3f})", fontsize=11)
        ax.set_xlabel("Training set size")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0.4, 1.05)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)

    # Hide unused subplots
    for idx in range(n_models, rows * cols):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Learning Curves — Bias-Variance Tradeoff Analysis\n"
        "Small gap = good generalization | Large gap = overfitting | Both low = underfitting",
        fontsize=12, y=1.03,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved learning curves to %s", save_path)
