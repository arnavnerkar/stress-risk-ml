"""Inference script: load a saved model and predict on new data."""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .feature_engineering import add_derived_features
from .utils import get_project_root, load_model, setup_logging

logger = logging.getLogger("stress_risk_ml")


def predict(
    model_path: Path,
    preprocessor_path: Path,
    label_encoder_path: Path,
    input_data: pd.DataFrame,
) -> pd.DataFrame:
    """Run inference on new data using a saved model and preprocessor.

    Args:
        model_path: Path to the saved model (.joblib).
        preprocessor_path: Path to the saved preprocessor (.joblib).
        label_encoder_path: Path to the saved label encoder (.joblib).
        input_data: DataFrame with the same feature columns as training data.

    Returns:
        DataFrame with predictions and probabilities appended.
    """
    model = load_model(model_path)
    preprocessor = load_model(preprocessor_path)
    label_encoder = load_model(label_encoder_path)

    # Add derived features
    df = add_derived_features(input_data)

    # Drop target if present
    if "stress_level" in df.columns:
        df = df.drop(columns=["stress_level"])

    # Transform features
    X = preprocessor.transform(df)

    # Predict
    y_pred_encoded = model.predict(X)
    y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)

    result = input_data.copy()
    result["predicted_stress_level"] = y_pred_labels

    # Add probabilities if the model supports it
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(X)
        for idx, cls in enumerate(label_encoder.classes_):
            result[f"prob_{cls}"] = probas[:, idx].round(4)

    return result


def main() -> None:
    """CLI entry point for prediction."""
    parser = argparse.ArgumentParser(description="Predict stress risk on new data")
    parser.add_argument(
        "input_csv", type=Path, help="Path to input CSV with feature columns"
    )
    parser.add_argument(
        "--model", type=str, default="gradient_boosting",
        help="Model name (matches filename in results/models/), default: gradient_boosting",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output CSV path. If omitted, prints to stdout.",
    )
    args = parser.parse_args()

    setup_logging("INFO")
    root = get_project_root()

    model_path = root / "results" / "models" / f"{args.model}.joblib"
    preprocessor_path = root / "results" / "models" / "preprocessor.joblib"
    label_encoder_path = root / "results" / "models" / "label_encoder.joblib"

    for p in [model_path, preprocessor_path, label_encoder_path]:
        if not p.exists():
            logger.error("Required file not found: %s", p)
            logger.error("Run main.py first to train models and save artifacts.")
            sys.exit(1)

    input_data = pd.read_csv(args.input_csv)
    logger.info("Loaded %d rows from %s", len(input_data), args.input_csv)

    result = predict(model_path, preprocessor_path, label_encoder_path, input_data)

    if args.output:
        result.to_csv(args.output, index=False)
        logger.info("Predictions saved to %s", args.output)
    else:
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()
