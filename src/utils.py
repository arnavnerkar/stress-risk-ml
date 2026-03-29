"""Utility functions for the stress risk ML pipeline."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np


def get_project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parent.parent


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the project logger.

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR).

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger("stress_risk_ml")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger


def save_metrics(metrics: dict[str, Any], path: Path) -> None:
    """Save evaluation metrics to a JSON file.

    Args:
        metrics: Dictionary of metric name to value.
        path: Output file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    def _convert(obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable = json.loads(json.dumps(metrics, default=_convert))
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)


def save_model(model: Any, path: Path) -> None:
    """Persist a trained model to disk using joblib.

    Args:
        model: Trained sklearn estimator.
        path: Output file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Any:
    """Load a persisted model from disk.

    Args:
        path: Path to the joblib file.

    Returns:
        The deserialized model.
    """
    return joblib.load(path)
