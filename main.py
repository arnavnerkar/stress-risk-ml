#!/usr/bin/env python3
"""
Multivariate Psychosocial Stress Risk Modeling
================================================
End-to-end ML pipeline: data generation -> preprocessing -> feature engineering
-> model training (with cross-validation & hyperparameter tuning) -> evaluation
-> visualization.

Usage:
    python main.py
    python main.py --samples 2000 --cv-folds 10 --log-level DEBUG
    python main.py --data-path data/custom.csv --no-tune
"""

import argparse
import sys
from pathlib import Path

import yaml

from src.data_loader import load_dataset
from src.evaluate import (
    evaluate_all_models,
    plot_confusion_matrices,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_learning_curves,
    plot_model_comparison,
    plot_shap_summary,
    print_results,
)
from src.feature_engineering import add_derived_features, select_top_features
from src.models import get_models, get_param_grids
from src.preprocessing import preprocess
from src.train import train_all_models
from src.utils import get_project_root, save_metrics, save_model, setup_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Psychosocial Stress Risk Prediction Pipeline"
    )
    parser.add_argument(
        "--data-path", type=Path, default=None,
        help="Path to an existing CSV dataset. If omitted, synthetic data is generated.",
    )
    parser.add_argument(
        "--samples", type=int, default=None,
        help="Number of synthetic samples to generate (default: from config).",
    )
    parser.add_argument(
        "--cv-folds", type=int, default=None,
        help="Number of cross-validation folds (default: from config).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility (default: from config).",
    )
    parser.add_argument(
        "--log-level", type=str, default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: from config).",
    )
    parser.add_argument(
        "--config", type=Path, default=None,
        help="Path to YAML config file (default: config.yaml in project root).",
    )
    parser.add_argument(
        "--no-tune", action="store_true",
        help="Skip hyperparameter tuning (faster, uses defaults).",
    )
    return parser.parse_args()


def load_config(config_path: Path | None) -> dict:
    """Load the YAML configuration file.

    Args:
        config_path: Explicit path, or None to use the default.

    Returns:
        Configuration dictionary.
    """
    if config_path is None:
        config_path = get_project_root() / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}


def main() -> None:
    """Execute the full stress-risk ML pipeline."""
    args = parse_args()
    cfg = load_config(args.config)

    # Resolve settings: CLI args override config
    seed = args.seed or cfg.get("data", {}).get("seed", 42)
    n_samples = args.samples or cfg.get("data", {}).get("n_samples", 1500)
    cv_folds = args.cv_folds or cfg.get("training", {}).get("cv_folds", 5)
    test_size = cfg.get("data", {}).get("test_size", 0.20)
    log_level = args.log_level or cfg.get("logging", {}).get("level", "INFO")
    tune = not args.no_tune and cfg.get("training", {}).get("tune_hyperparameters", True)
    tuning_iter = cfg.get("training", {}).get("tuning_iter", 30)
    feature_selection_k = cfg.get("feature_selection", {}).get("top_k", 15)
    do_feature_selection = cfg.get("feature_selection", {}).get("enabled", True)

    root = get_project_root()
    plots_dir = root / cfg.get("output", {}).get("plots_dir", "results/plots")
    metrics_path = root / cfg.get("output", {}).get("metrics_file", "results/metrics.json")
    model_dir = root / cfg.get("output", {}).get("model_dir", "results/models")

    logger = setup_logging(log_level)
    logger.info("=" * 60)
    logger.info("Stress Risk ML Pipeline — Starting")
    logger.info("=" * 60)

    # ── 1. Load data ─────────────────────────────────────────────────────
    # CLI --data-path overrides config path
    data_path = args.data_path
    if data_path is None:
        cfg_path = cfg.get("data", {}).get("path")
        if cfg_path:
            data_path = root / cfg_path
    df = load_dataset(path=data_path, n_samples=n_samples, seed=seed)
    logger.info("Dataset shape: %s", df.shape)

    # ── 2. Feature engineering ───────────────────────────────────────────
    df = add_derived_features(df)

    # ── 3. Visualize raw data ────────────────────────────────────────────
    plot_correlation_heatmap(df, plots_dir / "correlation_heatmap.png")

    # ── 4. Preprocess ────────────────────────────────────────────────────
    data = preprocess(df, test_size=test_size, seed=seed)

    # ── 5. Feature selection ─────────────────────────────────────────────
    if do_feature_selection:
        selected_names, mask = select_top_features(
            data.X_train, data.y_train, data.feature_names, k=feature_selection_k
        )
        data.X_train = data.X_train[:, mask]
        data.X_test = data.X_test[:, mask]
        data.feature_names = selected_names

    # ── 6. Train models ──────────────────────────────────────────────────
    models = get_models(seed=seed)
    param_grids = get_param_grids() if tune else None

    fitted_models, cv_results = train_all_models(
        models,
        data.X_train,
        data.y_train,
        cv_folds=cv_folds,
        seed=seed,
        param_grids=param_grids,
        tune=tune,
        tuning_iter=tuning_iter,
    )

    # ── 7. Evaluate on test set ──────────────────────────────────────────
    class_names = list(data.label_encoder.classes_)
    all_metrics = evaluate_all_models(fitted_models, data.X_test, data.y_test, class_names)

    # Add cross-validation summary to metrics
    for name in all_metrics:
        cv = cv_results[name]
        all_metrics[name]["cv_accuracy_mean"] = float(cv["test_accuracy"].mean())
        all_metrics[name]["cv_f1_mean"] = float(cv["test_f1"].mean())
        all_metrics[name]["cv_recall_mean"] = float(cv["test_recall"].mean())

    # ── 8. Print results and find best model ─────────────────────────────
    best_model_name = print_results(all_metrics)

    # ── 9. Save artifacts ────────────────────────────────────────────────
    save_metrics(all_metrics, metrics_path)
    logger.info("Metrics saved to %s", metrics_path)

    model_dir.mkdir(parents=True, exist_ok=True)
    for name, model in fitted_models.items():
        safe_name = name.lower().replace(" ", "_")
        save_model(model, model_dir / f"{safe_name}.joblib")

    # Save preprocessor and label encoder for inference
    save_model(data.preprocessor, model_dir / "preprocessor.joblib")
    save_model(data.label_encoder, model_dir / "label_encoder.joblib")
    logger.info("Models + preprocessor saved to %s", model_dir)

    # ── 10. Generate plots ───────────────────────────────────────────────
    plot_model_comparison(all_metrics, plots_dir / "model_comparison.png")
    plot_confusion_matrices(
        fitted_models, data.X_test, data.y_test, class_names,
        plots_dir / "confusion_matrices.png",
    )

    # Feature importance for tree-based models
    for name in ["Decision Tree", "Random Forest"]:
        if name in fitted_models:
            safe_name = name.lower().replace(" ", "_")
            plot_feature_importance(
                fitted_models[name],
                data.feature_names,
                name,
                plots_dir / f"feature_importance_{safe_name}.png",
            )

    # Learning curves (bias-variance tradeoff analysis)
    plot_learning_curves(
        fitted_models, data.X_train, data.y_train,
        plots_dir / "learning_curves.png",
        cv_folds=cv_folds, seed=seed,
    )

    # SHAP for the best model
    if best_model_name in fitted_models:
        safe_name = best_model_name.lower().replace(" ", "_")
        plot_shap_summary(
            fitted_models[best_model_name],
            data.X_test,
            data.feature_names,
            best_model_name,
            plots_dir / f"shap_{safe_name}.png",
        )

    logger.info("All plots saved to %s", plots_dir)
    logger.info("=" * 60)
    logger.info("Pipeline complete. Best model: %s", best_model_name)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
